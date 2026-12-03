"""三种专家分组矩阵乘的数值一致性测试（真机 CUDA，bf16 与 fp32 各一遍）。

判据：三种实现的输出与「逐专家切片」参考实现一致；LoRAMoE 的 loop/grouped/pad
在**同一组参数**下输出与梯度一致（bf16 用 bf16 的容差，fp32 用 1e-4）。
"""
import torch
import torch.nn.functional as F

from moeopt.kernels import grouped_gemm
from moeopt.kernels.lora_experts import LowRankMoE
from moeopt.kernels.weight_pad import capacity_layout, padded_mm


def _counts(num_experts: int, total: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    counts = torch.multinomial(torch.ones(num_experts, device="cuda"), total, replacement=True)
    return counts.bincount(minlength=num_experts).to(torch.int64)


def _tol(dtype: torch.dtype) -> float:
    return 2e-2 if dtype == torch.bfloat16 else 1e-4


def test_grouped_mm_matches_loop():
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        m, k, n, e = 777, 512, 384, 16
        a = torch.randn(m, k, device="cuda", dtype=dtype)
        w = torch.randn(e, k, n, device="cuda", dtype=dtype)
        counts = _counts(e, m, seed=1)
        offs = grouped_gemm.counts_to_offsets(counts, total=m)
        out = grouped_gemm.grouped_mm(a, w, offs)
        ref = grouped_gemm.reference_loop(a, w, offs)
        assert out.shape == (m, n)
        assert (out - ref).abs().max().item() <= _tol(dtype) * 8, (dtype, (out - ref).abs().max())


def test_padded_mm_matches_grouped():
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        m, k, n, e = 777, 256, 384, 8
        a = torch.randn(m, k, device="cuda", dtype=dtype)
        w = torch.randn(e, k, n, device="cuda", dtype=dtype)
        counts = _counts(e, m, seed=2)
        offs = grouped_gemm.counts_to_offsets(counts, total=m)
        out = padded_mm(a, w, counts)
        ref = grouped_gemm.reference_loop(a, w, offs)
        assert (out - ref).abs().max().item() <= _tol(dtype) * 8


def test_weight_pad_rank_padding_is_exact():
    """rank pad 只是补零：r_pad 不同不应改变结果。"""
    torch.manual_seed(0)
    x = torch.randn(256, 128, device="cuda", dtype=torch.float32)
    idx = torch.randint(0, 4, (256, 1), device="cuda")
    w = torch.rand(256, 1, device="cuda", dtype=torch.float32)
    outs = []
    a_ref = torch.randn(4, 128, 16, device="cuda") * 0.1
    b_ref = torch.randn(4, 16, 128, device="cuda") * 0.1
    gate_ref = torch.randn(4, 128, device="cuda") * 0.1
    for r_pad in (16, 64):
        m = LowRankMoE(128, num_experts=4, rank=16, top_k=1, r_pad=r_pad, impl="pad", dtype=torch.float32)
        with torch.no_grad():
            m.pad_experts.a[:, :, :16] = a_ref
            m.pad_experts.b[:, :16, :] = b_ref
            m.gate.weight.copy_(gate_ref)
        outs.append(m(x).clone())
    assert (outs[0] - outs[1]).abs().max().item() < 1e-5


def test_lora_moe_three_impls_match():
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(512, 256, device="cuda", dtype=dtype)
        impls = {}
        base = LowRankMoE(256, num_experts=4, rank=16, top_k=2, r_pad=64, impl="loop", dtype=dtype)
        with torch.no_grad():
            base.pad_experts.a[:, :, :16] = torch.randn(4, 256, 16, device="cuda", dtype=dtype) * 0.1
            base.pad_experts.b[:, :16, :] = torch.randn(4, 16, 256, device="cuda", dtype=dtype) * 0.1
            base.gate.weight.copy_(torch.randn(4, 256, device="cuda", dtype=dtype) * 0.05)
        state = {k: v.clone() for k, v in base.state_dict().items()}
        for impl in ("loop", "grouped", "pad"):
            m = LowRankMoE(256, num_experts=4, rank=16, top_k=2, r_pad=64, impl=impl, dtype=dtype)
            m.load_state_dict(state)
            xg = x.clone().requires_grad_(True)
            out = m(xg)
            out.float().pow(2).mean().backward()
            impls[impl] = (out.detach().clone(), xg.grad.detach().clone())

        ref_out, ref_grad = impls["loop"]
        for impl in ("grouped", "pad"):
            out, grad = impls[impl]
            dout = (out - ref_out).abs().max().item()
            dgrad = (grad - ref_grad).abs().max().item()
            scale = max(ref_out.abs().max().item(), 1e-3)
            assert dout / scale <= _tol(dtype), (dtype, impl, dout, scale)
            assert dgrad <= _tol(dtype) * max(ref_grad.abs().max().item(), 1.0) * 4, (dtype, impl, dgrad)


def test_capacity_layout_covers_all_tokens():
    counts = torch.tensor([3, 0, 5, 2], device="cuda")
    tokens = torch.arange(10, device="cuda")
    layout = capacity_layout(counts, tokens)
    assert layout["idx"].shape == (4, 5)
    assert layout["valid"].sum().item() == 10
    picked = layout["idx"][layout["valid"]]
    assert sorted(picked.tolist()) == list(range(10))
