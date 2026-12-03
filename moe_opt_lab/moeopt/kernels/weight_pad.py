"""Weight Pad：小 rank / 少专家场景下的专家分组矩阵乘。

两个 pad：
  1. **rank pad**：把专家低秩权重从 r 补零到 r_pad（默认 64），让 tensor core
     的 K 维不再退化成 16→1 个 MMA tile；补的是**零**，所以数值严格不变。
  2. **capacity pad**：把每个专家的 token 补齐到同一长度 C，从而把「变长分组」
     变成一次等长 `bmm`，省掉 grouped kernel 的 offset/索引开销。

为什么小 rank/少专家时它赢：E 小 → 一次 bmm 的 batch 维足以打满 SM；r 小 →
grouped GEMM 每组 K=16，MMA 利用率极低，launch/索引反而占主导。
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F


def pad_rank(w: torch.Tensor, r_pad: int, dim: int) -> torch.Tensor:
    """把 rank 维补零到 r_pad（dim 指定 rank 所在维度，支持 -1 / -2）。"""
    r = w.shape[dim]
    if r > r_pad:
        raise ValueError(f"rank {r} > r_pad {r_pad}")
    if r == r_pad:
        return w
    if dim == -1:
        return F.pad(w, (0, r_pad - r))
    if dim == -2:
        return F.pad(w.transpose(-1, -2), (0, r_pad - r)).transpose(-1, -2)
    raise ValueError("dim 只支持 -1 / -2")


def capacity_layout(
    counts: torch.Tensor, tokens_sorted: torch.Tensor, capacity: Optional[int] = None
) -> Dict[str, torch.Tensor]:
    """counts/tokens_sorted → 等长 capacity 布局。

    返回：
      idx       [E, C] long —— 槽位 → **排序空间里的位置**（用于 gather 输入矩阵）
      token_ids [E, C] long —— 槽位 → 原始 token 下标（用于把结果散回 token 顺序）
      slot      [E, C] long —— 槽位在排序数组里的位置（用于取路由权重）
      valid     [E, C] bool —— 槽位是否真的有 token（无效槽位统一指向最后一个 token，
                  但在输入侧乘 valid、输出侧乘 0 权重，贡献恒为 0）
    """
    num_experts = counts.numel()
    total = tokens_sorted.numel()
    cap = capacity if capacity is not None else int(counts.max().item())
    starts = torch.cumsum(counts, 0) - counts
    pos = torch.arange(cap, device=counts.device)
    slot = (pos.unsqueeze(0) + starts.unsqueeze(1)).clamp(max=total - 1)   # [E, C]
    valid = pos.unsqueeze(0) < counts.unsqueeze(1)                        # [E, C]
    # 无效槽位不做 where 归零：它们指向最后一个 token，但输入侧乘 valid、输出侧乘 0 权重，
    # 贡献恒为 0。省两次 [E,C] 的 where（本机每次约 15us）。
    return {
        "idx": slot,
        "token_ids": tokens_sorted[slot],
        "valid": valid,
        "slot": slot,
        "capacity": cap,
    }



def padded_mm(
    a: torch.Tensor,
    w: torch.Tensor,
    counts: torch.Tensor,
    capacity: Optional[int] = None,
    k_pad: Optional[int] = None,
) -> torch.Tensor:
    """等长 bmm 版的 grouped GEMM。

    a: [M, K]（已按专家排序）、w: [E, K, N]、counts: [E]。
    k_pad 非空时把 K 补零到 k_pad（小 rank 场景下让 MMA 的 K 维不至于退化）。
    """
    if k_pad is not None and k_pad != a.shape[-1]:
        a = F.pad(a, (0, k_pad - a.shape[-1]))
        w = F.pad(w, (0, 0, 0, k_pad - w.shape[-2]))
    layout = capacity_layout(counts, torch.arange(a.shape[0], device=a.device), capacity)
    idx, valid = layout["idx"], layout["valid"]
    x = a.index_select(0, idx.reshape(-1)).reshape(*idx.shape, a.shape[-1])
    x = x * valid.unsqueeze(-1).to(x.dtype)
    y = torch.bmm(x, w)
    return _scatter(y, idx, valid, a.shape[0])


def _scatter(
    y: torch.Tensor, idx: torch.Tensor, valid: torch.Tensor, total: int, apply_valid: bool = True
) -> torch.Tensor:
    flat_idx = idx.reshape(-1)
    flat = y.reshape(-1, y.shape[-1])
    if apply_valid:
        flat = flat * valid.reshape(-1, 1).to(y.dtype)
    out = y.new_zeros((total, y.shape[-1]))
    return out.index_add_(0, flat_idx, flat)



class WeightPadExperts(torch.nn.Module):
    """低秩专家（LoRA 形式）的 weight-pad 实现。

    a: [E, H, r_pad] 降维、b: [E, r_pad, H] 升维，pad 区域恒为 0：
    a 的 pad 列使 h 的 pad 通道恒为 0，b 的 pad 行使贡献恒为 0，数值上严格等价于 r 维。
    参数直接以 padded 形状持有，forward 里不需要再拷贝/补齐。
    """

    def __init__(self, num_experts: int, hidden: int, rank: int, r_pad: int = 64,
                 dtype: torch.dtype = torch.bfloat16, device="cuda"):
        super().__init__()
        if r_pad < rank:
            raise ValueError(f"r_pad {r_pad} < rank {rank}")
        self.num_experts, self.hidden, self.rank, self.r_pad = num_experts, hidden, rank, r_pad
        a = torch.zeros(num_experts, hidden, r_pad, dtype=dtype, device=device)
        b = torch.zeros(num_experts, r_pad, hidden, dtype=dtype, device=device)
        torch.nn.init.kaiming_uniform_(a[:, :, :rank], a=5 ** 0.5)
        torch.nn.init.zeros_(b[:, :rank, :])
        self.a = torch.nn.Parameter(a)
        self.b = torch.nn.Parameter(b)

    def forward(
        self,
        x: torch.Tensor,
        layout: Dict[str, torch.Tensor],
        weights: torch.Tensor,
        scatter_index: Optional[torch.Tensor] = None,
        out_size: Optional[int] = None,
        apply_valid: bool = True,
    ) -> torch.Tensor:
        idx, valid = layout["idx"], layout["valid"]
        e, c = idx.shape
        xg = x.index_select(0, idx.reshape(-1)).reshape(e, c, x.shape[-1])
        xg = xg * valid.unsqueeze(-1).to(xg.dtype)
        h = F.silu(torch.bmm(xg, self.a))
        y = torch.bmm(h, self.b)
        y = y * weights.unsqueeze(-1).to(y.dtype)
        index = idx if scatter_index is None else scatter_index
        return _scatter(y, index, valid, out_size if out_size is not None else x.shape[0], apply_valid)



