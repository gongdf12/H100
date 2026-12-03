#!/usr/bin/env python3
"""性能基准：朴素 O(Q×P) 归属 vs 扫描线 O(P log P + Q log Q) 归属。

测什么
------
`PyStackIndex.resolve_many`（生产路径）与 `naive_resolve_many`（基线）回答同一个
问题：时刻 ts 最内层的 python_function 是谁。区别只在复杂度：

    naive: 每条查询都全量扫一遍 python_function -> O(Q × P)
    fast : 每个线程一条扫描线，每个 python_function 只 push/pop 一次 -> O(P + Q)

Python 层面朴素实现慢，跑 400MB / 3.5GB 要几十小时，所以脚本分两段：

  1. **小规模实测**：在几千~几万条查询上把两种实现都跑一遍，得到 µs/查询对；
  2. **外推 + 实测**：用 (1) 的 µs/查询对 × 大 trace 的 Q×P 外推 naive 耗时，
     再把 fast 在 400MB / 3.5GB 合成 trace 上真跑一遍（含解析、建链、聚合）。

用法:
    PYTHONPATH=src python scripts/02_bench.py                 # 默认 400MB
    PYTHONPATH=src python scripts/02_bench.py --big 3.7e9     # 加跑 ~4GB
    PYTHONPATH=src python scripts/02_bench.py --skip-big      # 只跑小规模

实测结果与结论见 ``docs/VERIFICATION.md`` §5。
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from proftrace import load_model
from proftrace.chain import Chains
from proftrace.diag import Diagnostics
from proftrace.stackcache import PyStackIndex, naive_resolve_many
from proftrace.synth import synth_trace


def _rss_mb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _queries(model):
    """模拟生产路径的查询集合：所有 cpu_op 的 (线程, ts)。"""
    op = model.op
    keys = [(op["pid"][i], op["tid"][i]) for i in range(op.n)]
    tss = [op["ts"][i] for i in range(op.n)]
    return keys, tss


def measure_small(workdir: Path, leaves: int) -> dict:
    """小规模实测：同一批查询分别走 naive / fast。"""
    trace = workdir / f"small_{leaves}.json"
    meta = synth_trace(trace, steps=1, py_per_step=leaves, ops_per_py=1,
                       kernels_per_op=1, hot_leaf=None)
    model = load_model(trace)
    keys, tss = _queries(model)
    q, p_num = len(keys), model.py.n

    t0 = time.perf_counter()
    got_fast = PyStackIndex(model).resolve_many(keys, tss)
    t_fast = time.perf_counter() - t0

    t0 = time.perf_counter()
    got_naive = naive_resolve_many(model, keys, tss)
    t_naive = time.perf_counter() - t0

    pairs = max(1, q * p_num)
    return {"leaves": leaves, "queries": q, "py_events": p_num,
            "fast_s": t_fast, "naive_s": t_naive, "same": got_fast == got_naive,
            "naive_us_per_pair": t_naive / pairs * 1e6,
            "fast_us_per_query": t_fast / max(1, q) * 1e6,
            "events": meta["events"]}


def measure_big(workdir: Path, target_bytes: float, ops_per_py: int = 2) -> dict:
    """大 trace 实测 fast 全链路（解析 + 建链 + 聚合），不跑 naive。"""
    tag = f"{int(target_bytes / 1e6)}MB"
    trace = workdir / f"bench_{tag}.json"
    if not trace.exists():
        # 合成器按事件数建；实测有效密度 ≈ 243B/事件（1 事件 = 1 条 chrome JSON 记录，
        # 与 ops_per_py / kernels_per_op 基本无关），据此把文件大小控制在目标值 ±10% 内。
        # 表格里打印的永远是真实大小，tag 只是目标值。
        synth_trace(trace, steps=10, target_events=int(target_bytes / 243),
                    ops_per_py=ops_per_py, kernels_per_op=2, hot_leaf=None)
    size = trace.stat().st_size
    t0 = time.perf_counter()
    model = load_model(trace)
    t_parse = time.perf_counter() - t0
    t0 = time.perf_counter()
    chains = Chains(model, algo="fast")
    t_chain = time.perf_counter() - t0
    t0 = time.perf_counter()
    summary = Diagnostics(model, chains).summary()
    t_diag = time.perf_counter() - t0
    op = model.op
    return {"tag": tag, "mb": size / 2 ** 20, "events": model.n_events,
            "kernels": model.kn.n, "py_events": model.py.n, "queries": op.n,
            "parse_s": t_parse, "chain_s": t_chain, "diag_s": t_diag,
            "total_s": t_parse + t_chain + t_diag, "rss_mb": _rss_mb(),
            "coverage": summary["coverage"],
            "pairs": op.n * max(1, model.py.n)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="out/synth")
    ap.add_argument("--big", type=float, default=400e6, help="大 trace 字节数")
    ap.add_argument("--skip-big", action="store_true")
    args = ap.parse_args()
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    print("## 1) 小规模实测（naive vs fast，同一批查询）\n")
    print("| python_function | 查询数 | naive | fast | 加速比 | 结果一致 "
          "| naive µs/查询对 | fast µs/查询 |")
    print("|---|---|---|---|---|---|---|---|")
    smalls = []
    for leaves in (200, 400, 800, 1600):
        r = measure_small(workdir, leaves)
        smalls.append(r)
        print(f"| {r['py_events']:,} | {r['queries']:,} | {r['naive_s']:.2f}s "
              f"| {r['fast_s'] * 1e3:.2f}ms | {r['naive_s'] / max(1e-9, r['fast_s']):,.0f}× "
              f"| {'✓' if r['same'] else '✗'} | {r['naive_us_per_pair']:.3f} "
              f"| {r['fast_us_per_query']:.3f} |")
    naive_rate = sum(r["naive_us_per_pair"] for r in smalls) / len(smalls)
    fast_rate = sum(r["fast_us_per_query"] for r in smalls) / len(smalls)
    ok = all(r["same"] for r in smalls)

    if not args.skip_big:
        print("\n## 2) 大 trace 全链路（fast）\n")
        print("| trace | 事件 | kernel | python_function | 查询数 | 解析 | 建链 "
              "| 聚合 | 合计 | RSS | 覆盖率 |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        bigs = []
        for target in ((args.big,) if args.big < 1e9 else (400e6, args.big)):
            r = measure_big(workdir, target)
            bigs.append(r)
            print(f"| {r['tag']} ({r['mb']:.0f}MB) | {r['events']:,} | {r['kernels']:,} "
                  f"| {r['py_events']:,} | {r['queries']:,} | {r['parse_s']:.1f}s "
                  f"| {r['chain_s']:.1f}s | {r['diag_s']:.1f}s | **{r['total_s']:.1f}s** "
                  f"| {r['rss_mb']:,.0f}MB | {r['coverage'] * 100:.2f}% |")

        print("\n## 3) 朴素实现外推（naive µs/查询对 × 查询数 × python_function 数）\n")
        print("| trace | 查询对 (Q×P) | 外推 naive | 实测 fast | 加速比 |")
        print("|---|---|---|---|---|")
        for r in bigs:
            proj = r["pairs"] * naive_rate / 1e6
            print(f"| {r['tag']} | {r['pairs']:.3g} | **{proj / 3600:.1f} 小时** "
                  f"| {r['total_s']:.1f}s | {proj / r['total_s']:,.0f}× |")
        print(f"\n外推系数：naive {naive_rate:.3f} µs/查询对，fast {fast_rate:.3f} µs/查询"
              "（小规模实测均值；naive 在 Python 层是纯双重循环，系数与规模无关）。")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
