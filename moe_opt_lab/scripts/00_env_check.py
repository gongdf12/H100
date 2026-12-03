"""00 —— 环境与能力探测，落盘 results/env.json。

产出三件事：
  1. 环境指纹（torch/CUDA/GPU/SM/flash-attn-4 版本），所有后续数字都挂在它下面；
  2. 关键能力是否可用：`torch._grouped_mm`、`flex_attention`、`flash_attn.cute`；
  3. **SDPA 后端取证**：同一组 q/k/v，causal bool mask vs 加性 blockwise mask，
     各自落到哪个 kernel（这就是「blockwise hybrid mask 把 SDPA 打回 mem-efficient」的现场证据）。
"""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from moeopt.bench import classify_sdpa_kernels, env_info, kernel_stats, write_json  # noqa: E402
from moeopt.attn.masks import additive_mask, blockwise_hybrid_mask  # noqa: E402


def probe_sdpa(seq: int = 2048, prefix: int = 512, batch: int = 2, heads: int = 16, dim: int = 128):
    torch.manual_seed(0)
    q, k, v = [torch.randn(batch, heads, seq, dim, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    causal_bool = torch.ones(seq, seq, device="cuda", dtype=torch.bool).tril()
    hybrid = blockwise_hybrid_mask(seq, [prefix, seq - prefix], prefix_blocks=1, device="cuda")
    cases = {
        "causal_bool_mask": lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=causal_bool),
        "is_causal": lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True),
        "blockwise_additive_mask": lambda: F.scaled_dot_product_attention(
            q, k, v, attn_mask=additive_mask(hybrid, torch.bfloat16)
        ),
    }
    out = {}
    for name, fn in cases.items():
        stats = kernel_stats(fn)
        out[name] = {
            "buckets": classify_sdpa_kernels(stats["kernels"]),
            "top_kernels": stats["kernels"][:5],
            "total_cuda_us": stats["total_cuda_us"],
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "results" / "env.json"))
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--prefix", type=int, default=512)
    args = parser.parse_args()

    info = env_info()
    try:
        from torch.nn.attention.flex_attention import flex_attention  # noqa: F401

        info["flex_attention"] = True
    except Exception as exc:  # noqa: BLE001
        info["flex_attention"] = f"unavailable: {type(exc).__name__}"
    info["sdpa_flags"] = {
        "flash": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math": torch.backends.cuda.math_sdp_enabled(),
    }

    try:
        from transformers import __version__ as tf_version

        info["transformers"] = tf_version
    except Exception as exc:  # noqa: BLE001
        info["transformers"] = f"unavailable: {type(exc).__name__}"
    try:
        import triton

        info["triton"] = triton.__version__
    except Exception as exc:  # noqa: BLE001
        info["triton"] = f"unavailable: {type(exc).__name__}"

    from moeopt.attn import fa4, flex  # noqa: F401  (仅探测可导入性)

    info["probe"] = probe_sdpa(args.seq, args.prefix)
    write_json(args.out, info)

    print(f"[env] {info['gpu']} SM{info['capability']} torch={info['torch']} cuda={info['cuda']}")
    print(f"[env] grouped_mm={info['grouped_mm']} flex_attention={info['flex_attention']} "
          f"flash_attn_4={info['flash_attn_4']}")
    for name, row in info["probe"].items():
        print(f"[sdpa] {name:26s} buckets={row['buckets']} top={row['top_kernels'][0]['kernel'][:60]}")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
