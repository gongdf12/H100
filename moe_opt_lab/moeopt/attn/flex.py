"""torch 原生 flex_attention：用 `create_block_mask` 把 mask 编译成 block 级稀疏索引。

优点：纯 PyTorch，不依赖第三方 wheel；mask_mod 由 inductor 编译进 kernel，
      不会再生成 `[S, S]` 的加性 mask，因此不会把 SDPA 打回 mem-efficient。
代价：首次调用要编译（几十秒级），mask 稀疏化只在 block 粒度生效。
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from .masks import block_ids

_FLEX = None


def _get_flex():
    global _FLEX
    if _FLEX is None:
        from torch.nn.attention.flex_attention import flex_attention

        _FLEX = torch.compile(flex_attention, dynamic=False)
    return _FLEX


def make_mask_mod(seq: int, blocks: Sequence[int], prefix_blocks: int = 1, device="cuda"):
    bid = block_ids(seq, blocks, device).to(torch.int64)

    def mask_mod(b, h, q_idx, kv_idx):
        bi, bj = bid[q_idx], bid[kv_idx]
        return (bj <= bi) | ((bi < prefix_blocks) & (bj < prefix_blocks))

    return mask_mod, bid


def flex_blockwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    blocks: Sequence[int],
    prefix_blocks: int = 1,
    block_mask=None,
):
    """q/k/v: [B, H, S, D]；返回 (out, block_mask)，block_mask 可复用以摊薄构建成本。"""
    from torch.nn.attention.flex_attention import create_block_mask

    seq = q.shape[-2]
    if block_mask is None:
        mask_mod, _ = make_mask_mod(seq, blocks, prefix_blocks, q.device)
        block_mask = create_block_mask(mask_mod, q.shape[0], q.shape[1], seq, seq, device=q.device)
    return _get_flex()(q, k, v, block_mask=block_mask), block_mask
