"""04 —— Blockwise hybrid causal mask 的四条落地路径对比与取证。

对比对象（同 B/H/S/D/bf16）：
  1. ``sdpa_additive``：显式加性 mask 走 SDPA —— 简历里"被打回 mem-efficient"的现场；
  2. ``sdpa_is_causal``：纯 causal 的 flash 上界（mask 不同，只作延迟参照）；
  3. ``segmented``：按 block 分段调用 SDPA，无 mask 张量，全程 flash；
  4. ``flex``：torch 原生 flex_attention + create_block_mask（JIT mask）；
  5. ``fa4``：FlashAttention-4 CuTe `mask_mod`（JIT 生成 mask 的 SM90 kernel）。

每条路径都记录：延迟中位数、峰值显存增量、与 fp32 数学参考的 max-abs-diff，
以及 profiler 里的 kernel 归类（flash / mem_efficient / other），用于断言
"修复后 mem-efficient kernel 消失"。
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from moeopt.bench import classify_sdpa_kernels, cuda_time, env_info, kernel_stats, md_table, peak_mem, write_json  # noqa: E402
from moeopt.attn import fa4, flex, segmented  # noqa: E402
from moeopt.attn.masks import blockwise_hybrid_mask, reference_attention, sdpa_with_mask  # noqa: E402


def build_case(seq: int, blocks: int, prefix_blocks: int, batch: int, heads: int, dim: int, seed: int = 0):
    torch.manual_seed(seed)
    q, k, v = [torch.randn(batch, heads, seq, dim, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    block_list = [seq // blocks] * blocks
    mask = blockwise_hybrid_mask(seq, block_list, prefix_blocks, device="cuda")
    return q, k, v, block_list, mask



def run_path(name, fn, ref):
    row = {"path": name}
    try:
        fn()
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001
        row.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]})
        return row
    mem = peak_mem(fn, reset=True)
    timing = cuda_time(fn, warmup=3, iters=20)
    out = fn()
    diff = float((out.float() - ref.float()).abs().max().item()) if ref is not None else None
    stats = kernel_stats(fn)
    row.update(
        {
            "ok": True,
            "ms_median": timing["ms_median"],
            "ms_p10": timing["ms_p10"],
            "ms_p90": timing["ms_p90"],
            "peak_delta_gib": round(mem["delta_peak_gib"], 3),
            "max_abs_diff_vs_fp32_ref": diff,
            "buckets": classify_sdpa_kernels(stats["kernels"]),
            "top_kernels": [{"kernel": k["kernel"][:90], "calls": k["calls"]} for k in stats["kernels"][:4]],
        }
    )
    return row


def bench_seq(args, seq: int):
    q, k, v, blocks, mask = build_case(seq, args.blocks, args.prefix_blocks, args.batch, args.heads, args.dim)
    ref = reference_attention(q, k, v, mask)
    print(f"[S={seq}] blocks={blocks} prefix_blocks={args.prefix_blocks} "
          f"B={args.batch} H={args.heads} D={args.dim}", flush=True)

    rows = []
    rows.append(run_path("sdpa_additive", lambda: sdpa_with_mask(q, k, v, mask), ref))
    rows.append(run_path("sdpa_is_causal", lambda: sdpa_with_mask(q, k, v, is_causal=True), None))
    rows.append(run_path("segmented", lambda: segmented.segmented_blockwise(q, k, v, blocks, args.prefix_blocks), ref))
    rows.append(run_path("sdpa_causal_single", lambda: segmented.segmented_causal(q, k, v), None))

    t0 = time.perf_counter()
    _, block_mask = flex.flex_blockwise(q, k, v, blocks, args.prefix_blocks)
    flex_first = time.perf_counter() - t0
    torch.cuda.synchronize()
    rows.append(
        run_path("flex", lambda: flex.flex_blockwise(q, k, v, blocks, args.prefix_blocks, block_mask=block_mask)[0], ref)
    )
    rows[-1]["first_call_s"] = round(flex_first, 2)

    if fa4.fa4_available():
        mask_mod = fa4.make_mask_mod(blocks, args.prefix_blocks)
        t0 = time.perf_counter()
        fa4.fa4_blockwise(q, k, v, blocks, args.prefix_blocks, mask_mod=mask_mod)
        fa4_first = time.perf_counter() - t0
        torch.cuda.synchronize()
        rows.append(
            run_path("fa4", lambda: fa4.fa4_blockwise(q, k, v, blocks, args.prefix_blocks, mask_mod=mask_mod), ref)
        )
        rows[-1]["first_call_s"] = round(fa4_first, 2)
    else:
        rows.append({"path": "fa4", "ok": False, "error": "flash_attn.cute 不可用"})

    for row in rows:
        row.update({"seq": seq, "batch": args.batch, "heads": args.heads, "dim": args.dim})
        if row.get("ok"):
            print(f"  {row['path']:24s} {row['ms_median']:7.3f} ms  peak+{row['peak_delta_gib']:.2f} GiB  "
                  f"diff={row['max_abs_diff_vs_fp32_ref']}  buckets={row['buckets']}", flush=True)
        else:
            print(f"  {row['path']:24s} SKIP: {row['error']}", flush=True)
    return rows


def write_markdown(rows, path: pathlib.Path) -> None:
    md = ["# Blockwise hybrid causal mask：四条路径对比\n"]
    md.append(md_table(
        [
            {
                "S": r["seq"], "path": r["path"], "ms": r.get("ms_median"), "peak+GiB": r.get("peak_delta_gib"),
                "maxdiff": r.get("max_abs_diff_vs_fp32_ref"),
                "flash": (r.get("buckets") or {}).get("flash"),
                "mem_eff": (r.get("buckets") or {}).get("mem_efficient"),
                "first_call_s": r.get("first_call_s"),
            }
            for r in rows
        ],
        ["S", "path", "ms", "peak+GiB", "maxdiff", "flash", "mem_eff", "first_call_s"],
    ))
    md.append("\n## kernel 取证（top 3）\n")
    for r in rows:
        if r.get("ok") and r.get("top_kernels"):
            names = "; ".join(f"{k['kernel']}x{k['calls']}" for k in r["top_kernels"][:3])
            md.append(f"- `S={r['seq']}` **{r['path']}**: {names}")
    path.write_text("\n".join(md) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", default="1024,2048")
    parser.add_argument("--blocks", type=int, default=4, help="把序列等分成几个 block")
    parser.add_argument("--prefix-blocks", type=int, default=1)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--out", default=str(ROOT / "results" / "attn.json"))
    args = parser.parse_args()

    info = env_info()
    rows = []
    for seq in [int(s) for s in args.seqs.split(",")]:
        rows.extend(bench_seq(args, seq))

    # 断言：基线必须落到 mem-efficient；修复路径必须不再出现 mem-efficient
    checks = {}
    base = [r for r in rows if r["path"] == "sdpa_additive" and r.get("ok")]
    checks["baseline_uses_mem_efficient"] = all((r["buckets"]["mem_efficient"] > 0) for r in base)
    for path in ("segmented", "flex", "fa4"):
        sel = [r for r in rows if r["path"] == path and r.get("ok")]
        checks[f"{path}_no_mem_efficient"] = all(r["buckets"]["mem_efficient"] == 0 for r in sel) if sel else None
        checks[f"{path}_within_tol"] = all(
            (r["max_abs_diff_vs_fp32_ref"] or 0) < 2e-2 for r in sel
        ) if sel else None

    write_json(args.out, {"env": info, "config": vars(args), "rows": rows, "checks": checks})
    write_markdown(rows, ROOT / "results" / "attn.md")
    for key, value in checks.items():
        print(f"[check] {key} = {value}")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()

