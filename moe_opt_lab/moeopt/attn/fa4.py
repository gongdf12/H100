"""FlashAttention-4 (CuTe DSL) 自定义 mask：`mask_mod` 由 CuTe JIT 编译进 SM90 kernel。

这是对简历里「用 FlashAttention4 + CuTe JIT 生成 Prefix-LM Mask」最忠实的复现：
  * FA4 的 `flash_attn_func` 支持 `mask_mod` 回调，签名是
    `mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors) -> bool`；
  * 传入 mask_mod 后 FA4 会把 causal/window 常量置 False，改由 JIT 生成的
    mask 代码路径执行，因此额外的 mask 张量不再出现在显存里。

注意：FA4 的输入布局是 **BSHD**（不是 BHSD），与 SDPA/flex 相反，这里做转置封装。
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from .masks import block_ids


def _bshd(t: torch.Tensor) -> torch.Tensor:
    return t.transpose(1, 2).contiguous()


def make_mask_mod(blocks: Sequence[int], prefix_blocks: int = 1):
    """用**整数算术**表达 blockwise hybrid mask，供 CuTe JIT 编译。

    在 kernel 里 `q_idx/kv_idx` 是逐元素的 Int32 SSA 标量，**不能**拿来做 tensor
    下标（`TensorSSA` 不支持 `__index__`），所以 block 编号必须用整除算出来：

        bi = q_idx // block_size   →  allow = (bj <= bi)

    prefix 段（前 `prefix_blocks` 个 block）再叠加一条「prefix 内部双向」。
    要求各 block 等长（本仓库的 benchmark 都是等长切分）。
    """
    if len(set(blocks)) != 1:
        raise ValueError(f"FA4 mask_mod 只支持等长 block，收到 {blocks}")
    bs = int(blocks[0])
    prefix = int(sum(blocks[:prefix_blocks])) if prefix_blocks > 0 else 0

    def mask_mod(b, h, q_idx, kv_idx, seqlen_info=None, aux_tensors=None):
        allow = (kv_idx // bs) <= (q_idx // bs)
        if prefix > 0:
            allow = allow | ((q_idx < prefix) & (kv_idx < prefix))
        return allow

    return mask_mod


def fa4_blockwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    blocks: Sequence[int],
    prefix_blocks: int = 1,
    mask_mod=None,
) -> torch.Tensor:
    """q/k/v: [B, H, S, D]（BHSD）→ 同样形状的输出。"""
    from flash_attn.cute import flash_attn_func

    if mask_mod is None:
        mask_mod = make_mask_mod(blocks, prefix_blocks)
    out = flash_attn_func(_bshd(q), _bshd(k), _bshd(v), mask_mod=mask_mod)[0]
    return out.transpose(1, 2)


def fa4_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    from flash_attn.cute import flash_attn_func

    return flash_attn_func(_bshd(q), _bshd(k), _bshd(v), causal=True)[0].transpose(1, 2)


def fa4_available() -> bool:
    try:
        from flash_attn.cute import flash_attn_func  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False
