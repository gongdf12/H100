"""08 灵敏度扫描 + host 侧性能基线。

两件事：

A. 灵敏度（哪些 block 最怕 4bit）
   把每个 transformer block 的出口张量临时挂成 graph output，跑一次 fp32、一次 int4，
   比较每个 block 的相对误差 → 排名 + 中位数倍数。误差显著高于中位数的层，
   可以用 `06 --keep-fp16-file` 单独保 fp16（代价：每层约 +1.5MB 权重带宽/step）。

B. 性能基线（host 侧，非手机数据）
   * int4 vs fp32 的 transformer 单步延迟、加速比
   * 文本编码器一次性成本（只在 prompt 变化时跑）
   * VAE decode 成本
   * 用 `--phone-factor` 给一个 **粗略** 手机端外推（默认按单核 x86 的 2.5 倍慢估算，
     真实值必须实测；Android 上 4bit MatMulNBits 只有 CPU EP）

python scripts/08_benchmark_host.py
python scripts/08_benchmark_host.py --skip-sensitivity --threads 4
"""
from __future__ import annotations

import argparse
import os
import resource
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from _common import (
    S03,
    S06,
    S08,
    add_common_args,
    joint_seq_len,
    latent_hw,
    load_config,
    save_report,
    stage,
)
from sd3_edge.calibrate import block_sensitivity, make_transformer_feeds, recommend_keep_fp16
from sd3_edge.reference import Session
from sd3_edge.utils import LOG, write_json


def bench_onnx(
    path: Path, feeds: Dict[str, np.ndarray], threads: int, warmup: int = 2, iters: int = 5
) -> Dict[str, Any]:
    sess = Session(path, intra_op_threads=threads)
    for _ in range(warmup):
        sess.run(feeds)
    times: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(feeds)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return {
        "median_ms": round(float(times[len(times) // 2]), 2),
        "min_ms": round(float(times[0]), 2),
        "max_ms": round(float(times[-1]), 2),
        "iters": iters,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--keep-factor", type=float, default=1.5, help="超过中位数该倍数的 block 建议保 fp16")
    parser.add_argument("--keep-topk", type=int, default=4)
    parser.add_argument("--phone-factor", type=float, default=1.5, help="手机 8 核相对 host 8 线程的慢速倍数")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = stage(S08)
    report: Dict[str, Any] = {"threads": args.threads, "phone_factor": args.phone_factor}

    feeds = make_transformer_feeds(
        seed=args.seed,
        latent_hw=latent_hw(cfg),
        seq_len=joint_seq_len(cfg),
        joint_dim=int(cfg["text_encoder"]["joint_attention_dim"]),
        pooled_dim=int(cfg["text_encoder"]["pooled_projection_dim"]),
    )
    fp32_path = stage(S03) / "transformer_fp32.onnx"
    int4_path = stage(S06) / "transformer_int4.onnx"
    num_blocks = 24

    # ------------------------------ A. 灵敏度 ------------------------------
    if not args.skip_sensitivity and fp32_path.is_file() and int4_path.is_file():
        sens = block_sensitivity(
            fp32_path, int4_path, feeds, num_blocks=num_blocks, tmp_dir=out / "tmp", intra_op_threads=args.threads
        )
        keep = recommend_keep_fp16(sens, factor=args.keep_factor, top_k=args.keep_topk)
        keep_path = write_json(out / "keep_fp16.json", keep)
        write_json(out / "sensitivity.json", sens)
        report["sensitivity"] = {
            "median_rel_l2": sens["median_rel_l2"],
            "worst": sens["per_block_ranked"][:8],
            "keep_fp16": keep,
            "keep_fp16_file": str(keep_path),
        }
        LOG.info("建议 keep-fp16（依据灵敏度）: %s", keep or "无")
        LOG.info("如需生效：python scripts/06_quantize_int4.py --only transformer --keep-fp16-file %s", keep_path)

    # ------------------------------ B. 性能 ------------------------------
    if not args.skip_bench:
        bench: Dict[str, Any] = {}
        if int4_path.is_file():
            bench["transformer_int4"] = bench_onnx(int4_path, feeds, args.threads)
            bench["transformer_int4_single_thread"] = bench_onnx(int4_path, feeds, 1, warmup=1, iters=3)
        if fp32_path.is_file():
            bench["transformer_fp32"] = bench_onnx(fp32_path, feeds, args.threads, warmup=1, iters=3)
        if "transformer_int4" in bench and "transformer_fp32" in bench:
            bench["speedup_vs_fp32"] = round(
                bench["transformer_fp32"]["median_ms"] / max(bench["transformer_int4"]["median_ms"], 1e-6), 2
            )

        vae_path = stage(S06) / "vae_decoder.onnx"
        if vae_path.is_file():
            lat = make_transformer_feeds(seed=args.seed, latent_hw=latent_hw(cfg))["hidden_states"]
            bench["vae_decode"] = bench_onnx(vae_path, {"latents": lat}, args.threads, warmup=1, iters=3)

        for name in ("clip_l", "clip_g", "t5"):
            p = stage(S06) / f"{name}_int4.onnx"
            if p.is_file():
                ids = np.ones((1, 77), dtype=np.int64)
                bench[f"{name}_int4"] = bench_onnx(p, {"input_ids": ids}, args.threads, warmup=1, iters=3)

        # 端到端外推：CFG 下每步 2 次 transformer 前向（uncond + cond）
        #
        # ⚠ 用 8 线程（= 手机大核数）而不是单线程：MatMulNBits 的单核效率极低
        #   （本机 1 线程 13.5s / 8 线程 2.1s，几乎线性，说明是**每核算力**受限），
        #   拿单线程乘系数会把手机估成 30 分钟，纯属误导。
        steps = int(cfg["sampling"]["num_inference_steps"])
        if "transformer_int4" in bench:
            per_fwd = bench["transformer_int4"]["median_ms"] * args.phone_factor
            per_step = per_fwd * 2.0
            text_ms = sum(
                bench.get(f"{n}_int4", {}).get("median_ms", 0.0) * args.phone_factor
                for n in ("clip_l", "clip_g", "t5")
            )
            vae_ms = bench.get("vae_decode", {}).get("median_ms", 0.0) * args.phone_factor
            total = (per_step * steps + text_ms + vae_ms) / 1000.0
            bench["phone_estimate"] = {
                "assumption": (
                    f"手机 8 核 ≈ host {args.threads} 线程 × {args.phone_factor}（粗估；"
                    "ARM 有 dotprod/i8mm，4bit 路径通常比同频 x86 更划算，务必实测）"
                ),
                "per_forward_ms": round(per_fwd, 1),
                "per_step_ms": round(per_step, 1),
                "steps": steps,
                "denoise_s": round(per_step * steps / 1000.0, 1),
                "text_s": round(text_ms / 1000.0, 2),
                "vae_s": round(vae_ms / 1000.0, 2),
                "total_s": round(total, 1),
                "range_s": [round(total * 0.6, 1), round(total * 2.0, 1)],
            }
            LOG.info(
                "手机端外推（%d 步, CFG）：约 %.1f 分钟（区间 %.1f~%.1f 分钟，每步 %.0f ms）",
                steps,
                total / 60.0,
                total * 0.6 / 60.0,
                total * 2.0 / 60.0,
                per_step,
            )
        if "speedup_vs_fp32" in bench and bench["speedup_vs_fp32"] < 1.0:
            LOG.warning(
                "本机 int4 比 fp32 慢（x%.2f）：x86 上 fp32 AVX-512 GEMM 极快，而 MatMulNBits 更像"
                "每核算力受限的 dequant 循环；手机上恰恰相反（内存带宽与 4bit 缓存命中更关键）。"
                "所以这个比值不能直接当作端上收益。",
                bench["speedup_vs_fp32"],
            )
        report["bench"] = bench

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)
    report["host"] = {"threads": args.threads, "peak_rss_gb": round(rss, 2), "cpu_count": os.cpu_count()}

    save_report(S08, report)
    LOG.info("下一步：python scripts/09_pack_android_assets.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

