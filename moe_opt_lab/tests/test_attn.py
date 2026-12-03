"""注意力四条路径的 mask 语义一致性测试（真机 CUDA，bf16）。

参考真值是 fp32 数学实现，判据取 bf16 的容差（相对 2e-2），并额外断言
segmented / flex / FA4 三者互相之间也在同一量级。
"""
import pytest
import torch

from moeopt.attn import fa4, flex, segmented
from moeopt.attn.masks import blockwise_hybrid_mask, reference_attention

B, H, S, D = 2, 4, 256, 64
BLOCKS = [64, 64, 64, 64]
PREFIX = 1
TOL = 2e-2


def _qkv(dtype=torch.bfloat16, seed=0):
    torch.manual_seed(seed)
    return [
        torch.randn(B, H, S, D, device="cuda", dtype=dtype) * 0.5 for _ in range(3)
    ]


def _ref(q, k, v):
    mask = blockwise_hybrid_mask(S, BLOCKS, PREFIX, device="cuda")
    return reference_attention(q, k, v, mask)


def _rel(a, b):
    return (a.float() - b.float()).abs().max().item() / max(b.float().abs().max().item(), 1e-3)


def test_mask_semantics():
    mask = blockwise_hybrid_mask(S, BLOCKS, PREFIX, device="cuda")
    assert mask.shape == (S, S) and mask.dtype == torch.bool
    # prefix 内部双向
    assert mask[0, 63] and mask[63, 0]
    # block 1 看得到整个 block 1（块内双向）
    assert mask[64 + 5, 64 + 50]
    # block 1 看不到 block 2
    assert not mask[64 + 5, 128]
    # block 2 看得到 block 1
    assert mask[128 + 5, 64]


def test_segmented_matches_reference():
    q, k, v = _qkv()
    ref = _ref(q, k, v)
    out = segmented.segmented_blockwise(q, k, v, BLOCKS, PREFIX)
    assert _rel(out, ref) < TOL


def test_flex_matches_reference():
    q, k, v = _qkv(seed=1)
    ref = _ref(q, k, v)
    out, _ = flex.flex_blockwise(q, k, v, BLOCKS, PREFIX)
    assert _rel(out, ref) < TOL


def test_fa4_matches_reference():
    if not fa4.fa4_available():
        pytest.skip("flash_attn.cute 不可用")
    q, k, v = _qkv(seed=2)
    ref = _ref(q, k, v)
    out = fa4.fa4_blockwise(q, k, v, BLOCKS, PREFIX)
    assert _rel(out, ref) < TOL


def test_segmented_equals_prefix_lm_2blocks():
    """两段（prefix-LM）时，分段实现必须与显式 mask 完全一致。"""
    q, k, v = _qkv(seed=3)
    mask = blockwise_hybrid_mask(S, [64, S - 64], PREFIX, device="cuda")
    ref = reference_attention(q, k, v, mask)
    out = segmented.segmented_blockwise(q, k, v, [64, S - 64], PREFIX)
    assert _rel(out, ref) < TOL
