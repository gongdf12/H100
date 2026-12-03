"""把 Qwen1.5-MoE 的 `Qwen2MoeSparseMoeBlock` 换成 grouped GEMM 实现。

HF 原实现每层对 60 个专家各跑 3 个小 GEMM（gate/up/down），一层 180 个 kernel，
每个 <5us —— 完全是 launch-bound。这里改成：

    router → sort/permute → gate_up([E, H, 2I]) 一次 grouped → silu → down 一次 grouped
          → 乘路由权重 → scatter-add

保持与 HF 完全一致的数学语义（softmax(fp32) → topk → norm_topk_prob → 加权求和），
并用 `impl="loop"` 保留原路径作为同进程对照/数值基准。
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels import grouped_gemm


class GroupedQwen2MoeBlock(nn.Module):
    def __init__(self, orig, impl: str = "grouped", keep_orig: bool = False):
        super().__init__()
        self.impl = impl
        self.num_experts: int = orig.num_experts
        self.top_k: int = orig.top_k
        self.norm_topk_prob: bool = orig.norm_topk_prob
        self.gate = orig.gate
        self.shared_expert = orig.shared_expert
        self.shared_expert_gate = orig.shared_expert_gate
        self.hidden_size = orig.gate.in_features
        # 原专家保留下来作为参考实现（会额外占一份参数显存，只在数值对比时开）
        self.orig_experts = orig.experts if keep_orig else None
        gate_up, down = grouped_gemm.stack_expert_weights(orig.experts)
        self.gate_up = nn.Parameter(gate_up.contiguous())   # [E, H, 2I]
        self.down = nn.Parameter(down.contiguous())         # [E, I, H]
        if keep_orig:
            for p in orig.experts.parameters():
                p.requires_grad_(False)

    # ---- 路由（与 HF 逐行等价） ----
    def route(self, x: torch.Tensor):
        router_logits = self.gate(x)
        weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        weights, selected = torch.topk(weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return selected, weights.to(x.dtype)

    def _loop(self, x: torch.Tensor, selected: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """HF 原路径：one_hot → 逐专家 index/GEMM/index_add（对照基线）。"""
        if self.orig_experts is None:
            raise RuntimeError("impl='loop' 需要 keep_orig=True")
        out = torch.zeros_like(x)
        expert_mask = F.one_hot(selected, num_classes=self.num_experts).permute(2, 1, 0)
        for expert_idx in torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero():
            expert_layer = self.orig_experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))
            current_state = x[None, top_x].reshape(-1, x.shape[-1])
            current_hidden = expert_layer(current_state) * weights[top_x, idx, None]
            out.index_add_(0, top_x, current_hidden.to(x.dtype))
        return out

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = hidden_states.shape
        x = hidden_states.reshape(-1, shape[-1])
        selected, weights = self.route(x)

        if self.impl == "loop":
            final = self._loop(x, selected, weights)
        else:
            packed = grouped_gemm.permute_tokens(x, selected, weights, self.num_experts)
            y = grouped_gemm.grouped_mlp(packed["perm_x"], self.gate_up, self.down, packed["offs"])
            y = y * packed["perm_w"].unsqueeze(-1)
            final = grouped_gemm.scatter_back(y, packed["tokens"], x.shape[0])

        shared = self.shared_expert(x) * torch.sigmoid(self.shared_expert_gate(x))
        return (final + shared).reshape(shape)


def moe_blocks(model) -> List[nn.Module]:
    from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeSparseMoeBlock

    return [m for m in model.modules() if isinstance(m, Qwen2MoeSparseMoeBlock)]


def patch_model(model, impl: str = "grouped", keep_orig: bool = False):
    """就地把每个 MoE 层的 mlp 换成 GroupedQwen2MoeBlock，返回被替换的层数。"""
    count = 0
    for layer in model.model.layers:
        block = layer.mlp
        if block.__class__.__name__ == "Qwen2MoeSparseMoeBlock":
            layer.mlp = GroupedQwen2MoeBlock(block, impl=impl, keep_orig=keep_orig)
            count += 1
    return count


def grouped_param_names(model) -> List[str]:
    return [n for n, _ in model.named_parameters() if n.endswith(("gate_up", "down"))]
