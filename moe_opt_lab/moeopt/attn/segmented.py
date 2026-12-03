"""分段 flash：把 blockwise hybrid mask 变成"每段一次非 causal SDPA"。

原理见 `masks.py` 的推导：block i 的 query 允许的 key 恰好是 `[0, end_i)`，
与 query 在 block 内的位置无关 → 每段等价于一次无 mask 的 cross-attention，
SDPA 因此可以一直留在 flash 后端，不需要任何显存里的 mask 张量。

代价：最后一层 block 仍是全量 kv（O(S²)），中间 block 平均只看到一半 kv，
总算力约为 `S²·(B+1)/(2B)`，B=4 时是纯 causal 的 1.25 倍。
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F

from .masks import block_ends


def segmented_blockwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    blocks: Sequence[int],
    prefix_blocks: int = 1,
    log: Optional[List[dict]] = None,
) -> torch.Tensor:
    """q/k/v: [B, H, S, D] → [B, H, S, D]。"""
    ends = block_ends(blocks)
    out = torch.empty_like(q)
    start = 0
    for blk, end in enumerate(ends):
        # prefix 段只看 prefix 自身；其余段看 [0, end)
        kv_end = ends[prefix_blocks - 1] if blk < prefix_blocks else end
        seg = F.scaled_dot_product_attention(
            q[:, :, start:end], k[:, :, :kv_end], v[:, :, :kv_end], is_causal=False
        )
        out[:, :, start:end] = seg
        if log is not None:
            log.append({"block": blk, "q_len": end - start, "kv_len": kv_end})
        start = end
    return out


def segmented_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """纯 causal 的上界对照（单次 flash，无分段）。"""
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)
