"""FlashAttention-4 (CuTe DSL) 自定义 mask：`mask_mod` 由 CuTe JIT 编译进 SM90 kernel。

这是对简历里「用 FlashAttention4 + CuTe JIT 生成 Prefix-LM Mask」最忠实的复现：
  * FA4 的 `flash_attn_func` 支持 `mask_mod` 回调，签名是
    `mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors) -> bool`；
  * 传入 mask_mod 后 FA4 会把 causal/window 常量置 False，改由 JIT 生成的
    mask 代码路径执行，因此额外的 mask 张量不再出现在显存里；
  * 可配合 `block_sparse_tensors`（BlockSparseTensorsTorch）跳过全掩码块，
    对全可见块省去逐元素 mask_mod 判定。

注意：FA4 的输入布局是 **BSHD**（不是 BHSD），与 SDPA/flex 相反，这里做转置封装。
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from .masks import block_ids, blockwise_hybrid_mask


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


def make_block_sparse_tensors(
    batch: int,
    heads: int,
    seq: int,
    blocks: Sequence[int],
    prefix_blocks: int = 1,
    tile_m: int = 128,
    tile_n: int = 128,
    device: torch.device | str = "cuda",
):
    """为 FA4 构造 block-sparse 索引（BlockSparseTensorsTorch）。

    将 [seq, seq] 掩码按 (tile_m, tile_n) 分块，区分：
      * full block：块内全部可见（跳过逐元素 mask_mod）；
      * mask block：块内部分可见（仅对边界块执行 mask_mod）；
      * empty block：块内全部不可见（直接跳过，不加载 K/V）。
    """
    from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch

    allow = blockwise_hybrid_mask(seq, blocks, prefix_blocks, device="cpu")
    num_m = (seq + tile_m - 1) // tile_m
    num_n = (seq + tile_n - 1) // tile_n

    mask_cnt = torch.zeros((num_m,), dtype=torch.int32)
    mask_idx = torch.zeros((num_m, num_n), dtype=torch.int32)
    full_cnt = torch.zeros((num_m,), dtype=torch.int32)
    full_idx = torch.zeros((num_m, num_n), dtype=torch.int32)

    for m in range(num_m):
        q0, q1 = m * tile_m, min((m + 1) * tile_m, seq)
        mc, fc = 0, 0
        for n in range(num_n):
            k0, k1 = n * tile_n, min((n + 1) * tile_n, seq)
            sub = allow[q0:q1, k0:k1]
            if bool(sub.all()):
                full_idx[m, fc] = n
                fc += 1
            elif bool(sub.any()):
                mask_idx[m, mc] = n
                mc += 1
        mask_cnt[m] = mc
        full_cnt[m] = fc

    def _expand(t: torch.Tensor) -> torch.Tensor:
        return t.unsqueeze(0).unsqueeze(0).expand(batch, heads, *t.shape).contiguous().to(device)

    return BlockSparseTensorsTorch(
        mask_block_cnt=_expand(mask_cnt),
        mask_block_idx=_expand(mask_idx),
        full_block_cnt=_expand(full_cnt),
        full_block_idx=_expand(full_idx),
    )


def fa4_blockwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    blocks: Sequence[int],
    prefix_blocks: int = 1,
    mask_mod=None,
    block_sparse_tensors=None,
    use_block_sparsity: bool = False,
) -> torch.Tensor:
    """q/k/v: [B, H, S, D]（BHSD）→ 同样形状的输出。"""
    from flash_attn.cute import flash_attn_func

    if mask_mod is None:
        mask_mod = make_mask_mod(blocks, prefix_blocks)
    if block_sparse_tensors is None and use_block_sparsity:
        block_sparse_tensors = make_block_sparse_tensors(
            q.shape[0], q.shape[1], q.shape[2], blocks, prefix_blocks, device=q.device
        )
    kwargs = {"mask_mod": mask_mod}
    if block_sparse_tensors is not None:
        kwargs["block_sparse_tensors"] = block_sparse_tensors
    out = flash_attn_func(_bshd(q), _bshd(k), _bshd(v), **kwargs)[0]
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
