"""Blockwise Hybrid Causal Mask 的语义定义与 fp32 数学参考实现。

约定（与简历里「blockwise hybrid causal mask」一致）：
  * 序列被切成若干 block（例如 4×512）；
  * block 之间 **causal**：block i 的 query 能看到 block 0..i 的所有 key；
  * block 之内 **双向**：同一 block 内不做 causal 截断（这是它与纯 causal 的差别，
    也是它没法用 `is_causal=True` 表达、只能靠显式 mask 的原因）；
  * 前 `prefix_blocks` 个 block 组成 prefix，prefix 内部任意可见（Prefix-LM 形态）。

关键洞察（segmented 路径的理论依据）：block i 的 query 允许的 key 集合恰好是
`[0, end_i)`，与 block i 内的 query 位置无关 —— 所以它等价于对 block i 做一次
**非 causal** 的注意力，kv 取前 `end_i` 个 token，完全不需要 mask 张量。
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F


def block_ends(blocks: Sequence[int]) -> List[int]:
    ends, acc = [], 0
    for b in blocks:
        acc += b
        ends.append(acc)
    return ends


def block_ids(seq: int, blocks: Sequence[int], device="cuda") -> torch.Tensor:
    """每个位置所属的 block 编号（0-based）。"""
    if sum(blocks) != seq:
        raise ValueError(f"blocks {blocks} 之和 {sum(blocks)} != seq {seq}")
    return torch.repeat_interleave(
        torch.arange(len(blocks), device=device), torch.tensor(blocks, device=device)
    ).to(torch.int32)


def blockwise_hybrid_mask(
    seq: int,
    blocks: Optional[Sequence[int]] = None,
    prefix_blocks: int = 1,
    device="cuda",
) -> torch.Tensor:
    """返回 [S, S] 的 bool mask（True = 可见）。"""
    if blocks is None:
        blocks = [seq]
    bid = block_ids(seq, blocks, device).to(torch.long)
    allow = bid.unsqueeze(1) >= bid.unsqueeze(0)           # [q, kv] block 级 causal
    if prefix_blocks > 0:
        pre = bid < prefix_blocks
        allow = allow | (pre.unsqueeze(1) & pre.unsqueeze(0))   # prefix 内部全双向
    return allow


def prefix_lm_mask(seq: int, prefix: int, device="cuda") -> torch.Tensor:
    return blockwise_hybrid_mask(seq, [prefix, seq - prefix], prefix_blocks=1, device=device)


def additive_mask(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """bool → 加性 mask（0 / -inf）。SDPA 拿到加性 mask 会退回 mem-efficient kernel，
    这正是简历里「Blockwise Hybrid Causal Mask 把 SDPA 从 flash 打回 mem-efficient」的机制。
    """
    return torch.zeros(mask.shape, dtype=dtype, device=mask.device).masked_fill(~mask, float("-inf"))


def reference_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """fp32 数学参考：[B, H, S, D] 输入输出，softmax 全程 fp32，作为数值真值。"""
    scale = scale if scale is not None else 1.0 / (q.shape[-1] ** 0.5)
    qf, kf, vf = q.float(), k.float(), v.float()
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf).to(q.dtype)


def sdpa_with_mask(q, k, v, mask=None, is_causal: bool = False):
    attn_mask = None
    if mask is not None:
        attn_mask = additive_mask(mask, q.dtype)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
