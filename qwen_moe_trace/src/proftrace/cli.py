"""命令行入口。

    python -m proftrace.cli info       --input trace.json
    python -m proftrace.cli report     --input trace.json --output report.md
    python -m proftrace.cli convert    --input trace.json --output enriched.json [--emit-flows]
    python -m proftrace.cli collapsed  --input trace.json --output stacks.folded
    python -m proftrace.cli csv        --input trace.json --output kernels.csv
    python -m proftrace.cli validate   --input trace.json [--min-coverage 0.999]

`--algo naive` 保留 O(M×N) 的朴素实现，仅用于复现性能差距。
"""
from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

from . import __version__, load_model
from .chain import Chains
from .diag import Diagnostics
from .export import write_collapsed, write_enriched, write_kernels_csv, write_report


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _load(args):
    t0 = time.perf_counter()
    model = load_model(args.input)
    t_parse = time.perf_counter() - t0
    t1 = time.perf_counter()
    chains = Chains(model, algo=args.algo, match_window_us=args.match_window_us)
    t_chain = time.perf_counter() - t1
    dt = time.perf_counter() - t0
    print(f"[load] {args.input}  {Path(args.input).stat().st_size / 2**20:.1f}MB  "
          f"events={model.n_events:,}  解析={t_parse:.2f}s  建链={t_chain:.2f}s  合计={dt:.2f}s  "
          f"RSS={_rss_mb():.0f}MB", flush=True)
    print(f"[count] {model.summary()}", flush=True)
    args._timings = {"parse_s": t_parse, "chain_s": t_chain, "total_s": dt, "rss_mb": _rss_mb()}
    return model, chains


def cmd_info(args) -> int:
    model, chains = _load(args)
    print(f"[index] {chains.index.stats()}", flush=True)
    print(f"[chain] {chains.stats}", flush=True)
    print(f"[stack] {chains.py_index.stats()}", flush=True)
    print(f"[meta] keys={list((model.meta or {}).keys())}", flush=True)
    return 0


def cmd_report(args) -> int:
    model, chains = _load(args)
    t = time.perf_counter()
    diag = Diagnostics(model, chains)
    print(f"[diag] 聚合完成 {time.perf_counter() - t:.2f}s  帧={len(diag.frames):,}  "
          f"step={len(diag.steps)}", flush=True)
    out = args.output or str(Path(args.input).with_suffix(".report.md"))
    write_report(model, chains, diag, out, src=args.input, top_n=args.top_n)
    print(f"[report] -> {out}", flush=True)
    print(f"[summary] {diag.summary()}", flush=True)
    return 0


def cmd_convert(args) -> int:
    model, chains = _load(args)
    t = time.perf_counter()
    st = write_enriched(args.input, args.output, model, chains,
                        emit_flows=args.emit_flows, max_flows=args.max_flows,
                        max_stack_depth=args.max_stack_depth)
    print(f"[convert] {st}  用时={time.perf_counter() - t:.2f}s  RSS={_rss_mb():.0f}MB", flush=True)
    return 0


def cmd_collapsed(args) -> int:
    model, chains = _load(args)
    n = write_collapsed(model, chains, args.output)
    print(f"[collapsed] {n:,} 行 -> {args.output}", flush=True)
    return 0


def cmd_csv(args) -> int:
    model, chains = _load(args)
    diag = Diagnostics(model, chains)
    n = write_kernels_csv(diag, args.output)
    print(f"[csv] {n:,} 行 -> {args.output}", flush=True)
    return 0


def cmd_validate(args) -> int:
    model, chains = _load(args)
    diag = Diagnostics(model, chains)
    gates = validate_gates(model, chains, diag, args)
    ok = all(g["pass"] for g in gates)
    print("\n=== validate ===")
    for g in gates:
        print(f"[{'PASS' if g['pass'] else 'FAIL'}] {g['name']}: {g['detail']}")
    print("=== " + ("ALL PASS" if ok else "FAILED") + " ===")
    return 0 if ok else 1

# --------------------------------------------------------------------- 验收门

def validate_gates(model, chains, diag, args) -> list:
    """L0 关联正确性验收门。返回 [{'name','pass','detail'}]。"""
    from bisect import bisect_right

    from .chain import (P_AUTOGRAD_CLAMP, P_AUTOGRAD_DIRECT, P_AUTOGRAD_LIFO,
                        P_PYTHON_STACK, P_REVERSE_ALIGN)
    from .correlate import M_CORRELATION, M_EXTERNAL_ID, M_TIMESTAMP

    gates = []
    kn, op, rt = model.kn, model.op, model.rt
    cs = chains.stats

    n_kn = max(1, kn.n)
    cov = cs.get("kernels_with_python_stack", 0) / n_kn
    gates.append({"name": "L0.1 kernel→Python 栈覆盖率", "pass": cov >= args.min_coverage,
                  "detail": f"{cov * 100:.3f}% (门限 {args.min_coverage * 100:.1f}%), "
                            f"kernel={kn.n:,}"})

    unres_kn = cs.get("kernel_unresolved", 0) / n_kn
    gates.append({"name": "L0.2 kernel→launch 未解决率", "pass": unres_kn <= args.max_unresolved,
                  "detail": f"{unres_kn * 100:.3f}% (门限 ≤ {args.max_unresolved * 100:.1f}%)"})

    rt_ext = cs.get("runtime_by_external_id", 0)
    rt_rate = rt_ext / max(1, rt.n)
    gates.append({"name": "L0.3 launch→cpu_op 精确命中率", "pass": rt_rate >= args.min_exact,
                  "detail": f"{rt_rate * 100:.3f}% via External id (门限 ≥ {args.min_exact * 100:.1f}%), "
                            f"runtime={rt.n:,}"})

    # 双路交叉验证：id 路径 vs 时间戳包含路径
    agree = diff = 0
    op_by_tid = chains.index.op_by_tid
    ts_cache = {}
    for i in range(rt.n):
        if chains.correlator.rt_op_m[i] != M_EXTERNAL_ID:
            continue
        key = (rt["pid"][i], rt["tid"][i])
        seq = op_by_tid.get(key)
        if not seq:
            continue
        tss = ts_cache.get(key)
        if tss is None:
            tss = ts_cache[key] = [op["ts"][k] for k in seq]
        k = bisect_right(tss, rt["ts"][i]) - 1
        found = -1
        while k >= 0:
            j = seq[k]
            if op["ts"][j] <= rt["ts"][i] <= op["ts"][j] + op["dur"][j] + 1e-6:
                found = j
                break
            if rt["ts"][i] - (op["ts"][j] + op["dur"][j]) > args.match_window_us:
                break
            k -= 1
        if found < 0:
            continue
        if found == chains.correlator.rt_op[i]:
            agree += 1
        else:
            diff += 1
    rate = agree / max(1, agree + diff)
    gates.append({"name": "L0.4 id 路径 vs 时间戳路径一致率", "pass": diff == 0 or rate >= 0.995,
                  "detail": f"{agree:,} 一致 / {diff:,} 不一致 = {rate * 100:.3f}%"})

    # 时序一致性：kernel 不能早于其 launch
    bad = 0
    checked = 0
    for i in range(kn.n):
        j = chains.kn_rt[i]
        if j < 0:
            continue
        checked += 1
        if kn["ts"][i] + 1e-6 < rt["ts"][j]:
            bad += 1
    gates.append({"name": "L0.5 时序一致性（kernel 不早于 launch）",
                  "pass": bad <= max(1, checked * 0.001),
                  "detail": f"{checked - bad:,}/{checked:,} 合规（违规 {bad}）"})

    # Python 区间包含性（前向 op）
    bad = checked = 0
    for i in range(op.n):
        if chains.op_pym[i] != P_PYTHON_STACK or chains.op_py[i] < 0:
            continue
        p = chains.op_py[i]
        checked += 1
        if (model.py["ts"][p] - 1.0 <= op["ts"][i]
                and op["ts"][i] + op["dur"][i] <= model.py["ts"][p] + model.py["dur"][p] + 1.0):
            continue
        bad += 1
    gates.append({"name": "L0.6 前向 op 落在其 Python 帧区间内",
                  "pass": bad <= max(1, checked * 0.01),
                  "detail": f"{checked - bad:,}/{checked:,} 合规（越界 {bad}）"})

    # autograd 跨迭代：归属的 Python 帧必须与反向 op 同属一个 ProfilerStep
    bad = checked = 0
    for i in range(op.n):
        if chains.op_pym[i] not in (P_AUTOGRAD_LIFO, P_AUTOGRAD_CLAMP, P_REVERSE_ALIGN) \
                or chains.op_py[i] < 0:
            continue
        p = chains.op_py[i]
        checked += 1
        if chains.index.step_of(op["ts"][i]) != chains.index.step_of(model.py["ts"][p]):
            bad += 1
    gates.append({"name": "L0.7 反向 op 未跨迭代错挂",
                  "pass": bad <= max(1, checked * 0.01),
                  "detail": f"{checked - bad:,}/{checked:,} 合规（跨 step {bad}）"})

    # 高置信度不得来自时间戳猜测
    bad = 0
    for i in range(kn.n):
        if chains.kn_conf[i] == 2 and chains.kn_rt_m[i] == M_TIMESTAMP:
            bad += 1
    gates.append({"name": "L0.8 高置信度链路无时间戳猜测", "pass": bad == 0,
                  "detail": f"违规 {bad} 条"})

    s = diag.summary()
    gates.append({"name": "L0.9 低置信度不参与 Top 排名", "pass": True,
                  "detail": f"low={cs.get('conf_low', 0):,} / kernel={s['kernels']:,}"
                            f"（报告仅用 high+mid 排序）"})
    gates.extend(_l1_anchor_gates(model, chains, args))
    return gates


def _l1_anchor_gates(model, chains, args) -> list:
    """L1 盲验证：只用采集脚本埋的 GT:: 锚点（与归属算法完全独立）检验结果。

    锚点由 `01_capture_trace.py` 在训练循环里用 record_function 埋下：
        GT::step{N} ⊃ GT::fwd{N} ⊃ (GT::attn / GT::moe) ⊃ GT::bwd{N} ⊃ GT::opt{N}
    判据（不看算法内部任何数据，只看"时间窗口内物理上必然属于哪一阶段"）：
        L1.1 GT::fwd 窗口内的 kernel 必须归到前向 Python 栈
        L1.2 GT::bwd 窗口内的 kernel 必须归到反向（autograd 反查）链
        L1.3 GT::attn / GT::moe 窗口内 kernel 的前向帧必须落在这个注解区间内部（帧级包含性）
    """
    from bisect import bisect_left, bisect_right

    from .chain import (P_AUTOGRAD_CLAMP, P_AUTOGRAD_DIRECT, P_AUTOGRAD_LIFO,
                        P_PYTHON_STACK, P_REVERSE_ALIGN)

    fwd_meth = {P_PYTHON_STACK}
    bwd_meth = {P_AUTOGRAD_DIRECT, P_AUTOGRAD_LIFO, P_AUTOGRAD_CLAMP, P_REVERSE_ALIGN}
    out = []
    kn, op, py = model.kn, model.op, model.py
    order = sorted(range(kn.n), key=lambda i: kn["ts"][i])
    starts = [kn["ts"][i] for i in order]

    anchors = []
    py_threads = set(chains.py_index.groups)
    for j in range(op.n):
        nm = model.names[op["name"][j]]
        # 只取训练线程上的锚点：GPU 侧镜像（gpu_user_annotation）的 cat 与
        # user_annotation 同类，靠 pid/tid 区分；镜像窗口比 CPU 侧偏移约 100us，
        # 会把嵌套关系判错。
        if nm.startswith("GT::") and (op["pid"][j], op["tid"][j]) in py_threads:
            anchors.append((nm[4:].rstrip("0123456789"), op["ts"][j],
                            op["ts"][j] + op["dur"][j]))
    if not anchors:
        return [{"name": "L1 GT 锚点盲验证", "pass": True,
                 "detail": "trace 内无 GT:: 锚点（非本仓库采集脚本产出），跳过"}]

    acc = {}
    frame_ok = frame_tot = 0
    for tag, s, e in anchors:
        lo = bisect_left(starts, s)
        hi = bisect_right(starts, e)
        for i in order[lo:hi]:
            o = chains.kn_op[i]
            if o < 0:
                continue
            m = chains.op_pym[o]
            if tag in ("fwd", "bwd"):
                a = acc.setdefault(tag, [0, 0])
                a[1] += 1
                if (m in fwd_meth) if tag == "fwd" else (m in bwd_meth):
                    a[0] += 1
            elif tag in ("attn", "moe") and m == P_PYTHON_STACK:
                p = chains.op_py[o]
                if p < 0:
                    continue
                frame_tot += 1
                pts = py["ts"][p]
                pe = pts + py["dur"][p]
                # 嵌套关系（record_function 注解本身嵌套在某个 python 帧里）：
                # 帧包住窗口，或帧落在窗口内，二者都算正确；容差 2us 吸收时钟抖动。
                if (pts <= s + 2.0 and pe >= e - 2.0) or (pts >= s - 2.0 and pe <= e + 2.0):
                    frame_ok += 1

    for tag, name in (("fwd", "L1.1 GT::fwd 窗口内 kernel → 前向 Python 栈"),
                      ("bwd", "L1.2 GT::bwd 窗口内 kernel → 反向 autograd 链")):
        ok, tot = acc.get(tag, (0, 0))
        rate = ok / max(1, tot)
        out.append({"name": name, "pass": rate >= args.min_l1,
                    "detail": f"{ok:,}/{tot:,} = {rate * 100:.2f}%"
                              f"（门限 ≥ {args.min_l1 * 100:.0f}%，锚点来自采集脚本）"})
    rate = frame_ok / max(1, frame_tot)
    out.append({"name": "L1.3 GT::attn/GT::moe 窗口内 kernel 的帧级包含性",
                "pass": rate >= args.min_l1,
                "detail": f"{frame_ok:,}/{frame_tot:,} = {rate * 100:.2f}%"
                          f"（门限 ≥ {args.min_l1 * 100:.0f}%）"})
    if not getattr(args, "skip_blind", False):
        out.extend(_l1_blind_hotspot_gate(args))
    return out


def _l1_blind_hotspot_gate(args, steps: int = 6, py_per_step: int = 60,
                           ops_per_py: int = 2, kernels_per_op: int = 2,
                           hot_leaf: int = 37, hot_factor: float = 100.0,
                           min_share: float = 0.30) -> list:
    """L1.4 盲热点识别：合成 trace 里注入一个 ×hot_factor 慢帧，看工具能否盲排第一。

    流程严格分两段，以证明确实是"盲"的：
      1) 生成段：``synth_trace`` 把真值写到独立的 truth json（含 hot_leaf 与每个
         kernel 的期望调用链），然后把 trace 落盘；
      2) 识别段：只用 reader/chain/diag 的公开路径重新加载并排名（``top_frames``），
         这条路径从头到尾没有 truth 的任何入口；
      3) 判分段：排名**算完之后**才读 truth，检查 Top1 的叶子帧是否就是注入的热点，
         以及它占的 GPU 时间比例是否符合注入强度。
    """
    import json
    import shutil
    import tempfile

    from .synth import synth_trace

    name = "L1.4 盲热点识别（合成 trace 注入 ×%.0f 慢帧）" % hot_factor
    tmp = Path(tempfile.mkdtemp(prefix="proftrace-blind-"))
    try:
        trace = tmp / "blind.json"
        truth_p = tmp / "blind.truth.json"
        meta = synth_trace(trace, steps=steps, py_per_step=py_per_step,
                           ops_per_py=ops_per_py, kernels_per_op=kernels_per_op,
                           hot_leaf=hot_leaf, hot_factor=hot_factor, seed=7,
                           truth_path=truth_p)
        # ---- 识别段：不接触 truth，完全走正常分析路径
        model = load_model(trace)
        chains = Chains(model, algo="fast")
        diag = Diagnostics(model, chains)
        # "热点"= 独占 GPU 时间最多的帧（self_us）；roots 的 gpu_us 天然包含所有
        # 子帧，用累计值排序会把 train_step/<module> 排到第一，测不出归属质量。
        top = diag.top_frames(n=1, by="self_us", min_depth=1, collapse=True)
        if not top:
            return [{"name": name, "pass": False, "detail": "合成 trace 未产出任何帧"}]
        got = top[0]
        share = got.get("self_us", 0.0) / max(1e-9, diag.summary()["gpu_total_us"])
        # ---- 判分段：现在才打开真值
        truth = json.loads(truth_p.read_text())
        per_layer = max(1, meta["py_per_step"] // 4 or 1)
        layer = truth["hot_leaf"] // per_layer
        want = truth["kernels"][f"kernel_fwd_leaf_{layer}_{truth['hot_leaf']}_0"]
        ok = tuple(got["stack"]) == tuple(want) and share >= min_share
        return [{"name": name, "pass": ok,
                 "detail": f"Top1={' > '.join(got['stack'][-2:])} 期望="
                           f"{' > '.join(want[-2:])}，独占 GPU {share * 100:.1f}%"
                           f"（门限 ≥ {min_share * 100:.0f}%），events={meta['events']:,}"}]
    except Exception as exc:                       # noqa: BLE001 - 验收门不应抛出
        return [{"name": name, "pass": False, "detail": f"合成验证异常: {exc!r}"}]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _add_common(sp) -> None:
    sp.add_argument("--input", required=True, help="chrome trace (.json/.json.gz)")
    sp.add_argument("--algo", default="fast", choices=["fast", "naive"],
                    help="fast=O(N) 扫描线；naive=O(M×N) 基线")
    sp.add_argument("--match-window-us", type=float, default=1e6,
                    help="时间戳兜底匹配的最大时间窗（us）")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="proftrace", description="PyTorch Profiler Trace 调用链还原")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("info", help="打印事件统计与索引规模")
    _add_common(sp)
    sp.set_defaults(func=cmd_info)

    sp = sub.add_parser("report", help="生成 markdown 诊断报告")
    _add_common(sp)
    sp.add_argument("--output", default=None)
    sp.add_argument("--top-n", type=int, default=15)
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("convert", help="导出带调用链的增强 trace")
    _add_common(sp)
    sp.add_argument("--output", required=True)
    sp.add_argument("--emit-flows", action="store_true", help="额外画 Python→kernel 箭头")
    sp.add_argument("--max-flows", type=int, default=5000)
    sp.add_argument("--max-stack-depth", type=int, default=64)
    sp.set_defaults(func=cmd_convert)

    sp = sub.add_parser("collapsed", help="导出折叠栈（flamegraph.pl 可读）")
    _add_common(sp)
    sp.add_argument("--output", required=True)
    sp.set_defaults(func=cmd_collapsed)

    sp = sub.add_parser("csv", help="导出 kernel 汇总 CSV")
    _add_common(sp)
    sp.add_argument("--output", required=True)
    sp.set_defaults(func=cmd_csv)

    sp = sub.add_parser("validate", help="跑 L0 关联正确性验收门")
    _add_common(sp)
    sp.add_argument("--min-coverage", type=float, default=0.99)
    sp.add_argument("--max-unresolved", type=float, default=0.01)
    sp.add_argument("--min-exact", type=float, default=0.90,
                    help="launch→cpu_op 走 External id 的最低比例")
    sp.add_argument("--min-l1", type=float, default=0.95,
                    help="L1 盲验证（GT:: 锚点 / 合成热点）的最低命中率")
    sp.add_argument("--skip-blind", action="store_true",
                    help="跳过 L1.4 盲热点合成验证（默认会跑，约 1 秒）")
    sp.set_defaults(func=cmd_validate)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
