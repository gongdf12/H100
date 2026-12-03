"""Grouped GEMM（变长分组矩阵乘）封装。

PyTorch 2.9 起有原生 `torch._grouped_mm`：语义与 Megablocks/DeepGEMM 的
`grouped_gemm` 一致（A 按组拼接、B 为 [E, K, N]、offs 为每组的**累计结束位置**），
SM90 上走 CUTLASS grouped kernel。这里只做一层薄封装 + 参考实现，方便数值对标。
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def available() -> bool:
    return hasattr(torch, "_grouped_mm")


def counts_to_offsets(counts: torch.Tensor, total: int | None = None) -> torch.Tensor:
    """每组 token 数 → 累计结束位置（int32）。

    注意：`torch._grouped_mm` 的 offs 是**累计结束位置**，最后一个必须等于 A 的行数，
    否则 kernel 里会触发 device-side assert（`offset <= tensor_ShapeA[0]`）。
    """
    offs = torch.cumsum(counts, 0, dtype=torch.int32)
    if total is not None and int(offs[-1]) != total:
        raise ValueError(f"offsets 末位 {int(offs[-1])} != A 行数 {total}")
    return offs


def grouped_mm(a: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """a: [M, K]；w: [E, K, N]；offs: [E] int32 累计结束位置 → [M, N]。"""
    if not available():
        raise RuntimeError("torch._grouped_mm 不可用（需要 PyTorch>=2.8 + SM90/SM100）")
    return torch._grouped_mm(a, w, offs)


def reference_loop(a: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """逐专家切片 mm 的参考实现：慢，但语义无歧义，作为数值真值。"""
    starts = [0] + offs[:-1].tolist()
    out = [a[s:e] @ w[i] for i, (s, e) in enumerate(zip(starts, offs.tolist()))]
    return torch.cat(out, dim=0) if out else a.new_zeros((0, w.shape[-1]))


def permute_tokens(
    x: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor, num_experts: int
) -> Dict[str, torch.Tensor]:
    """按专家重排 token：MoE 的标准前置步骤（sort + gather）。

    x: [T, H]，topk_idx/topk_w: [T, k] → 返回
      perm_x  [T*k, H]  已按专家分组的 token（保持原始顺序，stable sort）
      perm_w  [T*k]     对应的路由权重
      tokens  [T*k]     回填用的 token 下标
      counts  [E]，offs [E] int32 累计结束位置

    实现细节（省的是真金白银的 launch）：
      * 排序用 int32（本机实测 argsort int64 104us vs int32 60us）；
      * 稳定排序下 flat index 的第 k 位就是 token 下标，于是 `tokens = order // k`，
        免掉 arange+repeat_interleave+两次 gather。
    """
    k = topk_idx.shape[1]
    flat_experts = topk_idx.reshape(-1).to(torch.int32)
    flat_weights = topk_w.reshape(-1).to(x.dtype)
    _, order = torch.sort(flat_experts, stable=True)
    order = order.long()
    tokens = order // k
    counts = torch.bincount(flat_experts.long(), minlength=num_experts)
    return {
        "perm_x": x.index_select(0, tokens),
        "perm_w": flat_weights.index_select(0, order),
        "tokens": tokens,
        "counts": counts,
        "offs": counts_to_offsets(counts, total=x.shape[0] * k),
    }



def grouped_mlp(
    x: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    offs: torch.Tensor,
    act: str = "silu",
) -> torch.Tensor:
    """合并 gate/up 的 grouped MLP：一次 [K, 2I] + 一次 [I, H]。

    gate_up: [E, H, 2I]（gate 与 up 在 N 维拼接），down: [E, I, H]。
    相比 HF 每专家 3 次小 GEMM（60 专家 = 180 次 kernel），这里每层只要 2 次。
    """
    inter = down.shape[1]
    gu = grouped_mm(x, gate_up, offs)
    gate, up = gu[:, :inter], gu[:, inter:]
    if act == "silu":
        h = F.silu(gate) * up
    elif act == "gelu":
        h = F.gelu(gate) * up
    else:
        raise ValueError(act)
    return grouped_mm(h, down, offs)


def scatter_back(y: torch.Tensor, tokens: torch.Tensor, total_tokens: int, out: torch.Tensor | None = None) -> torch.Tensor:
    if out is None:
        out = y.new_zeros((total_tokens, y.shape[-1]))
    return out.index_add_(0, tokens, y)


def stack_expert_weights(experts) -> Tuple[torch.Tensor, torch.Tensor]:
    """把 ModuleList 里的 Qwen2MoeMLP 权重堆成 grouped GEMM 需要的 3D 布局。

    gate_up: [E, H, 2I] —— gate/up 的 weight 是 [I, H]，转置后在 N 维拼接
    down:    [E, I, H] —— down 的 weight 是 [H, I]，转置成 [I, H]
    """
    gate_up, down = [], []
    for expert in experts:
        gu = torch.cat([expert.gate_proj.weight, expert.up_proj.weight], dim=0)  # [2I, H]
        gate_up.append(gu.t().contiguous())                                     # [H, 2I]
        down.append(expert.down_proj.weight.t().contiguous())                   # [I, H]
    return torch.stack(gate_up), torch.stack(down)
