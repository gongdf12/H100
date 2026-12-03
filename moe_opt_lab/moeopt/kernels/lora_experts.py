"""LoRAMoE 形态的低秩专家：同一份参数，三种 expert 分组矩阵乘实现。

专家定义（低秩 / 少专家，对应简历里「小 rank、少专家 LoRAMoE」）：

    y(x) = base(x) + Σ_{i∈topk} w_i · B_i · silu(A_i · x)
    A_i ∈ R^{H×r}, B_i ∈ R^{r×H}, r ∈ {8..128}, E ∈ {2..16}

三种实现共享同一组参数（padded 持有，pad 区域恒为 0，因此数值严格等价）：
  * ``loop``    —— HF 式逐专家 index + 2 次小 GEMM（基线）
  * ``grouped`` —— permute + 2 次 ``torch._grouped_mm``（变长分组）
  * ``pad``     —— capacity 等长 + rank 补到 64 + 2 次 ``bmm``（Weight Pad）
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import grouped_gemm
from .weight_pad import WeightPadExperts, capacity_layout


class LowRankMoE(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_experts: int = 4,
        rank: int = 16,
        top_k: int = 2,
        r_pad: int = 64,
        impl: str = "pad",
        norm_topk_prob: bool = True,
        base: Optional[nn.Module] = None,
        base_gate: bool = False,
        capacity_factor: Optional[float] = None,
        dtype: torch.dtype = torch.bfloat16,
        device="cuda",
    ):
        super().__init__()
        assert impl in ("loop", "grouped", "pad"), impl
        self.hidden, self.num_experts, self.rank, self.top_k = hidden, num_experts, rank, top_k
        self.r_pad, self.impl, self.norm_topk_prob = r_pad, impl, norm_topk_prob
        self.capacity_factor = capacity_factor
        self.track_drop = False
        self.last_drop_fraction = 0.0
        self.gate = nn.Linear(hidden, num_experts, bias=False, dtype=dtype, device=device)
        self.pad_experts = WeightPadExperts(num_experts, hidden, rank, r_pad, dtype=dtype, device=device)
        self.base = base
        self.base_gate = nn.Linear(hidden, 1, bias=False, dtype=dtype, device=device) if base_gate else None
        if base is not None:
            for p in self.base.parameters():
                p.requires_grad_(False)

    # ---- 三种实现 ----
    def _loop(self, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        a = self.pad_experts.a[:, :, : self.rank]
        b = self.pad_experts.b[:, : self.rank, :]
        out = x.new_zeros((x.shape[0], x.shape[-1]))
        for e in range(self.num_experts):
            tok, pos = torch.where(idx == e)
            if tok.numel() == 0:
                continue
            xe = x.index_select(0, tok)
            ye = F.silu(xe @ a[e]) @ b[e]
            out.index_add_(0, tok, (ye * w[tok, pos, None]).to(out.dtype))
        return out

    def _grouped(self, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        packed = grouped_gemm.permute_tokens(x, idx, w, self.num_experts)
        a = self.pad_experts.a[:, :, : self.rank].contiguous()
        b = self.pad_experts.b[:, : self.rank, :].contiguous()
        h = F.silu(grouped_gemm.grouped_mm(packed["perm_x"], a, packed["offs"]))
        y = grouped_gemm.grouped_mm(h, b, packed["offs"])
        y = y * packed["perm_w"].unsqueeze(-1)
        return grouped_gemm.scatter_back(y, packed["tokens"], x.shape[0])

    def _pad(self, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        packed = grouped_gemm.permute_tokens(x, idx, w, self.num_experts)
        cap = None
        if self.capacity_factor is not None:
            # 静态 capacity：只用 host 已知的 M、E 算出，不做 .item() 同步（省 ~80us/层）。
            # 代价是超出的 token 会被丢掉，drop 比例记录在 last_drop_fraction。
            cap = max(1, int(math.ceil(packed["perm_x"].shape[0] / self.num_experts * self.capacity_factor)))
        layout = capacity_layout(packed["counts"], packed["tokens"], capacity=cap)
        wm = packed["perm_w"][layout["slot"]] * layout["valid"].to(packed["perm_w"].dtype)
        # 一次 gather + 两次 bmm + 一次 scatter，直接散回 token 顺序（不经过中间 perm 空间）。
        # weights 已经把无效槽位压成 0，所以 scatter 里不必再乘一次 valid。
        out = self.pad_experts(
            packed["perm_x"],
            layout,
            wm,
            scatter_index=layout["token_ids"],
            out_size=x.shape[0],
            apply_valid=False,
        )
        if self.track_drop:
            self.last_drop_fraction = float(1.0 - layout["valid"].sum().item() / packed["perm_x"].shape[0])
        return out





    # ---- 路由 + 分发 ----
    def route(self, x: torch.Tensor):
        logits = self.gate(x)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        w, idx = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob and self.top_k > 1:
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        return idx, w.to(x.dtype), logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        idx, w, _ = self.route(x)
        if self.impl == "loop":
            y = self._loop(x, idx, w)
        elif self.impl == "grouped":
            y = self._grouped(x, idx, w)
        else:
            y = self._pad(x, idx, w)
        if self.base is not None:
            base_out = self.base(x)
            if self.base_gate is not None:
                base_out = base_out * torch.sigmoid(self.base_gate(x))
            y = y + base_out
        return y.reshape(*shape)

    def expert_params(self):
        """LoRAMoE 微调时只训练路由 + 低秩专家。"""
        params = [self.pad_experts.a, self.pad_experts.b, self.gate.weight]
        if self.base_gate is not None:
            params.append(self.base_gate.weight)
        return params


def switch_impl(module: nn.Module, impl: str) -> nn.Module:
    """在已构造的模型上切换实现（参数不变），用于同一进程内对比三种实现。"""
    for m in module.modules():
        if isinstance(m, LowRankMoE):
            assert impl in ("loop", "grouped", "pad"), impl
            m.impl = impl
    return module


def count_flops(tokens: int, num_experts: int, top_k: int, hidden: int, rank: int) -> float:
    """低秩专家的前向 FLOPs 估算（只算 top-k 命中的那部分）。"""
    return 4.0 * tokens * top_k * hidden * rank
