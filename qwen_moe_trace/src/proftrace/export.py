"""导出层：增强 trace / 折叠栈 / kernel CSV / markdown 报告。

增强 trace 采用 **第二遍流式写**：第一遍解析建索引，第二遍边读边写、
只对 GPU kernel 事件注入调用链，其余事件原始字节直通 —— 不额外占内存。
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:                                  # 有 orjson 就用（快 2~3 倍），没有就退回标准库
    import orjson
except ImportError:                   # pragma: no cover - 取决于环境
    orjson = None

from .diag import STORM_US, Diagnostics
from .reader import TraceReader
from .schema import CAT_KN, CAT_MEM, cat_id


class _FlowWriter:
    __slots__ = ("out", "counter", "limit", "n")

    def __init__(self, out, limit: int) -> None:
        self.out = out
        self.counter = 1
        self.limit = limit
        self.n = 0

    def emit(self, src_pid, src_tid, ts, dst_ts, label: str) -> Optional[str]:
        if self.n >= self.limit:
            return None
        fid = self.counter
        self.counter += 1
        self.n += 1
        s = {"ph": "s", "id": fid, "pid": src_pid, "tid": src_tid, "ts": ts,
             "cat": "call_chain", "name": label}
        f = {"ph": "f", "id": fid, "pid": src_pid, "tid": src_tid, "ts": dst_ts,
             "cat": "call_chain", "name": label, "bp": "e"}
        return _dumps(s) + "," + _dumps(f)


def _dumps(obj) -> str:
    if orjson is not None:
        return orjson.dumps(obj).decode()
    import json
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _key_maps(model):
    """kernel 事件在原始文件里的定位方式：优先 Ev Idx，退化用 (pid,tid,ts,name)。"""
    kn = model.kn
    by_idx: Dict[int, int] = {}
    by_sig: Dict[Tuple[int, int, float, str], int] = {}
    for i in range(kn.n):
        idx = kn["idx"][i]
        if idx >= 0:
            by_idx[idx] = i
        else:
            by_sig[(kn["pid"][i], kn["tid"][i], round(kn["ts"][i], 3),
                    model.names[kn["name"][i]])] = i
    return by_idx, by_sig


def write_enriched(in_path, out_path, model, chains, *, emit_flows: bool = False,
                   max_flows: int = 5000, max_stack_depth: int = 64) -> Dict[str, int]:
    by_idx, by_sig = _key_maps(model)
    meta = model.meta or {}
    body = _dumps({k: v for k, v in meta.items() if k != "traceEvents"})[1:-1] if meta else ""
    out = open(out_path, "w", encoding="utf-8")
    try:
        out.write("{" + body + ("," if body else "") + '"traceEvents":[')
        first = True
        flows = _FlowWriter(out, max_flows)
        n_enriched = 0
        n_total = 0
        for raw, ev in TraceReader(in_path):
            n_total += 1
            c = cat_id(ev.get("cat"), ev.get("ph"))
            payload = None
            if c in (CAT_KN, CAT_MEM):
                a = ev.get("args") or {}
                i = None
                if "Ev Idx" in a:
                    try:
                        i = by_idx.get(int(a["Ev Idx"]))
                    except (TypeError, ValueError):
                        i = None
                if i is None:
                    i = by_sig.get((int(ev.get("pid") or 0), int(ev.get("tid") or 0),
                                    round(float(ev.get("ts") or 0.0), 3), ev.get("name") or ""))
                if i is not None:
                    stack = chains.kernel_stack(i)
                    new_args = dict(a)
                    new_args["python_stack"] = ";".join(stack)
                    new_args["call_chain"] = list(chains.kernel_chain(i)[:max_stack_depth])
                    new_args["chain_methods"] = list(chains.methods(i))
                    new_args["confidence"] = ("low", "mid", "high")[chains.kn_conf[i]]
                    lat = chains.launch_latency(i)
                    if lat >= 0:
                        new_args["launch_latency_us"] = round(lat, 3)
                    ovh = chains.op_overhead(i)
                    if ovh >= 0:
                        new_args["op_overhead_us"] = round(ovh, 3)
                    new_ev = dict(ev)
                    new_ev["args"] = new_args
                    payload = _dumps(new_ev)
                    n_enriched += 1
                    if emit_flows and stack:
                        o = chains.kn_op[i]
                        src_ts = model.op["ts"][o] if o >= 0 else float(ev.get("ts") or 0.0)
                        pid = model.op["pid"][o] if o >= 0 else int(ev.get("pid") or 0)
                        tid = model.op["tid"][o] if o >= 0 else int(ev.get("tid") or 0)
                        fl = flows.emit(pid, tid, src_ts, float(ev.get("ts") or 0.0), "chain")
                        if fl:
                            payload += "," + fl
            if payload is None:
                payload = raw
            if first:
                out.write(payload)
                first = False
            else:
                out.write("," + payload)
        out.write("]}")
    finally:
        out.close()
    return {"events_in": n_total, "kernels_enriched": n_enriched, "flows": flows.n,
            "bytes_out": Path(out_path).stat().st_size}


def write_collapsed(model, chains, out_path) -> int:
    """折叠栈（flamegraph.pl / speedscope 可直接吃）：Python 栈 + CPU Op，权重 = kernel GPU 时间。"""
    acc: Dict[Tuple[str, ...], float] = {}
    op, kn = model.op, model.kn
    names = model.names
    for i in range(kn.n):
        stack = chains.kernel_stack(i)
        if not stack:
            stack = ("<unresolved>",)
        o = chains.kn_op[i]
        key = stack + ((names[op["name"][o]],) if o >= 0 else ())
        acc[key] = acc.get(key, 0.0) + kn["dur"][i]
    rows = sorted(acc.items(), key=lambda kv: -kv[1])
    with open(out_path, "w", encoding="utf-8") as f:
        for key, us in rows:
            f.write(";".join(key) + f" {us:.3f}\n")
    return len(rows)


def write_kernels_csv(diag: Diagnostics, out_path) -> int:
    rows = diag.kernel_table()
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kernel", "count", "gpu_us", "avg_us", "max_us", "launch_lat_us",
                    "grid", "block", "occupancy_pct", "python_stack"])
        for r in rows:
            w.writerow([r["name"], r["count"], round(r["gpu_us"], 3), round(r["avg_us"], 3),
                        round(r["max_us"], 3), round(r["lat_us"], 3), r["grid"], r["block"],
                        r["occ"], ";".join(r["stack"])])
    return len(rows)


def _fmt(us: float) -> str:
    if us >= 1e6:
        return f"{us / 1e6:.3f}s"
    if us >= 1e3:
        return f"{us / 1e3:.2f}ms"
    return f"{us:.1f}us"


def _short(txt: str, n: int = 90) -> str:
    """表格单元格里的长文本：截断并转义 | （否则 markdown 表格会被撑坏）。"""
    txt = str(txt).replace("|", "\\|").replace("\n", " ")
    return txt if len(txt) <= n else txt[:n] + "…"


def _tbl(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def write_report(model, chains, diag: Diagnostics, out_path, *, src: str = "",
                 top_n: int = 15) -> str:
    s = diag.summary()
    cs = chains.stats
    L: List[str] = []
    L.append("# PyTorch Profiler Trace 调用链诊断报告\n")
    L.append(f"- 输入: `{src}`")
    L.append(f"- 生成工具: proftrace 0.1.0（Python Function → CPU Op → CUDA Runtime/Driver → GPU Kernel 全链还原）\n")

    L.append("## 1. 概览\n")
    L.append(_tbl(["指标", "值"], [
        ["事件总数", f"{s['events']:,}"],
        ["python_function", f"{model.py.n:,}"],
        ["cpu_op + user_annotation", f"{model.op.n:,}"],
        ["cuda_runtime + cuda_driver", f"{model.rt.n:,}"],
        ["kernel + memcpy/memset", f"{model.kn.n:,}"],
        ["GPU 时间（kernel 累加）", _fmt(s['gpu_total_us'])],
        ["GPU 时间跨度", _fmt(s['gpu_span_us'])],
        ["ProfilerStep 步数", str(s['steps'])],
        ["步内平均 GPU 利用率", f"{s['avg_step_util_pct']:.1f}%" if s['avg_step_util_pct'] is not None else "n/a"],
        ["Python 帧数（去重栈）", f"{s['frames']:,}"],
        ["kernel 归属覆盖率", f"{s['coverage'] * 100:.3f}%"],
    ]))
    if model.py.n:
        L.append(f"\n> **采集口径提醒**：trace 内含 {model.py.n:,} 条 `python_function` 事件，说明采集时开了 "
                 f"`with_stack=True`。Python 栈采集会给每个算子额外加几十微秒 CPU 开销，所以下文的 "
                 f"**GPU idle / CPU 调度开销** 里包含采集开销，绝对值高于真实训练稳态；"
                 f"调用链归属关系与相对占比不受影响。")

    L.append("\n## 2. 关联质量（L0 验收）\n")
    tot = max(1, model.kn.n)
    L.append(_tbl(["链路", "命中方式", "数量", "占比"], [
        ["kernel → launch", "correlation", f"{cs.get('kernel_by_correlation', 0):,}",
         f"{100.0 * cs.get('kernel_by_correlation', 0) / tot:.2f}%"],
        ["kernel → launch", "timestamp（兜底）", f"{cs.get('kernel_by_timestamp', 0):,}",
         f"{100.0 * cs.get('kernel_by_timestamp', 0) / tot:.2f}%"],
        ["kernel → launch", "unresolved", f"{cs.get('kernel_unresolved', 0):,}",
         f"{100.0 * cs.get('kernel_unresolved', 0) / tot:.2f}%"],
        ["launch → cpu_op", "external_id", f"{cs.get('runtime_by_external_id', 0):,}",
         f"{100.0 * cs.get('runtime_by_external_id', 0) / max(1, model.rt.n):.2f}%"],
        ["launch → cpu_op", "enclosing（兜底）", f"{cs.get('runtime_by_enclosing', 0):,}",
         f"{100.0 * cs.get('runtime_by_enclosing', 0) / max(1, model.rt.n):.2f}%"],
        ["launch → cpu_op", "nearest（兜底）", f"{cs.get('runtime_by_nearest', 0):,}",
         f"{100.0 * cs.get('runtime_by_nearest', 0) / max(1, model.rt.n):.2f}%"],
    ]))
    L.append("")
    L.append(_tbl(["置信度", "kernel 数", "占比"], [
        ["high（correlation + external_id + python 栈）", f"{cs.get('conf_high', 0):,}",
         f"{100.0 * cs.get('conf_high', 0) / tot:.2f}%"],
        ["mid（含时间戳兜底 / autograd 名字反查）", f"{cs.get('conf_mid', 0):,}",
         f"{100.0 * cs.get('conf_mid', 0) / tot:.2f}%"],
        ["low（猜测，不参与 Top 排名）", f"{cs.get('conf_low', 0):,}",
         f"{100.0 * cs.get('conf_low', 0) / tot:.2f}%"],
    ]))
    pym = cs.get("gpu_by_pym", {}) or {}
    gpu_all = max(1e-9, sum(pym.values()))
    label = {"python_stack": "前向直连（cpu_op → python 栈）",
             "autograd_live": "反向：同线程活跃栈",
             "autograd_lifo": "反向：算子名 LIFO 反查前向",
             "autograd_align": "反向：逆序拓扑 rank 插值",
             "autograd_clamp": "反向：step 窗口钳制（粗）",
             "unlinked": "未归属"}
    L.append("\n**反向归属方式（按 GPU 时间加权 —— attribution 质量的真实口径）**\n")
    L.append(_tbl(["归属方式", "GPU 时间", "占比"],
                  [[label.get(k, k), _fmt(v), f"{100.0 * v / gpu_all:.2f}%"]
                   for k, v in sorted(pym.items(), key=lambda kv: -kv[1])]))
    L.append(f"\n- 前向 op {cs.get('forward_ops', 0):,} / 反向 op {cs.get('backward_ops', 0):,}；"
             f"名字 LIFO 命中 {cs.get('autograd_lifo', 0):,}，逆序插值 {cs.get('autograd_align', 0):,}，"
             f"子 op 继承 {cs.get('autograd_ef_inherit', 0):,}，同线程活跃栈 {cs.get('autograd_live', 0):,}，"
             f"窗口钳制残留 {cs.get('autograd_clamp', 0):,}")

    def _stack_cell(stack) -> str:
        tail = [s for s in stack[-4:]]
        txt = " > ".join(tail)
        return txt if len(stack) <= 4 else "… > " + txt

    rows = diag.steps
    if rows:
        L.append("\n## 3. Step 概览\n")
        trs = []
        for r in rows[:20]:
            trs.append([r["step"], _fmt(r["dur"]), f"{r['kernels']:,}", _fmt(r["gpu_busy"]),
                        f"{r['util_pct']:.1f}%", _fmt(r["idle"]), str(r["gaps"]), str(r["kernels_storm"])])
        L.append(_tbl(["step", "时长", "kernel 数", "GPU busy", "利用率", "GPU idle", "间隙数", "<5us kernel"], trs))

    L.append("\n## 4. Top Python 帧（inclusive GPU 时间）\n")
    trs = []
    for r in diag.top_frames(top_n, by="gpu_us", min_depth=3):
        trs.append(["`" + _stack_cell(r["stack"]) + "`", f"{r['count']:,}", _fmt(r["gpu_us"]),
                    f"{100.0 * r['gpu_us'] / max(1e-9, s['gpu_total_us']):.1f}%", _fmt(r["self_us"]),
                    str(r["storm"])])
    L.append(_tbl(["Python 栈（末 4 层）", "kernel 数", "inclusive GPU", "占比", "self GPU", "<5us"], trs))

    L.append("\n## 5. Top Python 帧（self GPU 时间，不含子帧）\n")
    trs = []
    for r in diag.top_frames(top_n, by="self_us", min_depth=3):
        trs.append(["`" + _stack_cell(r["stack"]) + "`", f"{r['count']:,}", _fmt(r["self_us"]),
                    f"{100.0 * r['self_us'] / max(1e-9, s['gpu_total_us']):.1f}%",
                    "; ".join(f"{k}×{v}" for k, v in r["kernels"])[:110]])
    L.append(_tbl(["Python 栈（末 4 层）", "kernel 数", "self GPU", "占比", "主要 kernel"], trs))

    L.append("\n## 6. CPU 调度开销 Top（op 内、launch 之前的时间）\n")
    trs = []
    for r in diag.top_frames(top_n, by="op_overhead_us", min_depth=3):
        if r.get("op_overhead_us", 0) <= 0:
            continue
        trs.append(["`" + _stack_cell(r["stack"]) + "`", _fmt(r["op_overhead_us"]),
                    f"{r['op_overhead_us'] / max(1, r['count']):.2f}us/次",
                    _fmt(r.get("launch_lat_us", 0.0)),
                    f"{r.get('launch_lat_us', 0.0) / max(1, r['count']):.1f}us"])
    L.append(_tbl(["Python 栈", "op 内调度总时长", "单次", "排队延迟合计", "平均排队延迟"], trs)
             if trs else "（无数据）")

    idle_rows = [r for r in diag.top_frames(top_n * 3, by="idle_us", min_depth=4)
                 if r.get("idle_us", 0) > 0]
    L.append("\n## 7. GPU idle 归因（间隙期间 CPU 在做什么）\n")
    if idle_rows:
        trs = [["`" + _stack_cell(r["stack"]) + "`", _fmt(r["idle_us"])] for r in idle_rows[:top_n]]
        L.append(_tbl(["Python 栈（间隙起始时刻）", "归属 idle 时长"], trs))
    else:
        L.append("（无 > 1us 的 GPU 间隙）")

    L.append("\n## 8. Kernel Storm（< 5us 的碎片 kernel）\n")
    storm_rows = [r for r in diag.top_frames(top_n * 4, by="count", min_depth=3) if r["count"] >= 50]
    storm_rows = sorted(storm_rows, key=lambda r: -(r["storm"] / max(1, r["count"])))[:top_n]
    trs = [["`" + _stack_cell(r["stack"]) + "`", f"{r['storm']:,}/{r['count']:,}",
            f"{100.0 * r['storm'] / max(1, r['count']):.1f}%", _fmt(r["gpu_us"])] for r in storm_rows]
    L.append(_tbl(["Python 栈", "storm / 总数", "占比", "该帧 GPU 时间"], trs) if trs else "（无数据）")

    L.append("\n## 9. Top GPU kernel\n")
    trs = []
    for r in diag.kernel_table()[:top_n]:
        trs.append([f"`{_short(r['name'], 80)}`", f"{r['count']:,}", _fmt(r["gpu_us"]), f"{r['avg_us']:.2f}us",
                    f"{r['lat_us']:.1f}us", str(r["grid"]), str(r["block"]),
                    f"{r['occ']:.1f}%" if r["occ"] >= 0 else "n/a",
                    "`" + _stack_cell(r["stack"]) + "`"])
    L.append(_tbl(["kernel", "次数", "GPU 时间", "均值", "排队延迟", "grid", "block",
                   "占用率", "Python 栈"], trs))

    L.append("\n## 10. 自动结论与优化方向\n")
    gpu_total = max(1e-9, s["gpu_total_us"])
    depth1 = [v for k, v in diag.frames.items() if len(k) == 1]
    total_idle = sum(v.get("idle_us", 0.0) for v in depth1)
    total_ovh = sum(v.get("op_overhead_us", 0.0) for v in depth1)
    total_storm = sum(v["storm"] for v in depth1)
    n_kn = max(1, s["kernels"])
    bullets: List[str] = []
    top = diag.top_frames(1, by="gpu_us")
    if top:
        r = top[0]
        bullets.append(
            f"- **GPU 热点帧**：`{_stack_cell(r['stack'])}` —— {_fmt(r['gpu_us'])}，"
            f"占全部 kernel 时间 {100.0 * r['gpu_us'] / gpu_total:.1f}%（{r['count']:,} 个 kernel）。")
    if s["gpu_span_us"] > 0:
        bullets.append(f"- **GPU idle**：{_fmt(total_idle)}，占时间跨度 "
                       f"{100.0 * total_idle / max(1e-9, s['gpu_span_us']):.1f}%。"
                       + (" → 优先查 CPU 侧瓶颈 / 同步点，而不是继续优化 kernel 本体。"
                          if total_idle / max(1e-9, s["gpu_span_us"]) > 0.2 else ""))
    bullets.append(f"- **kernel 碎片化**：{total_storm:,}/{n_kn:,} 个 kernel 短于 {STORM_US:.0f}us"
                   f"（{100.0 * total_storm / n_kn:.1f}%）。"
                   + (" → 典型的逐元素/小算子风暴，建议算子融合、MoE grouped GEMM、或 CUDA Graph 捕获。"
                      if total_storm / n_kn > 0.5 else ""))
    if total_ovh > 0:
        bullets.append(f"- **CPU 调度开销**：op 内 launch 前的总耗时 {_fmt(total_ovh)}"
                       f"（相当于 kernel 时间的 {100.0 * total_ovh / gpu_total:.1f}%）。"
                       + (" → Python/ATen dispatch 已成瓶颈，建议 torch.compile / CUDA Graph / 减少每步 Python 逻辑。"
                          if total_ovh / gpu_total > 0.2 else ""))
    hot3 = diag.top_frames(3, by="self_us", min_depth=3)
    if hot3 and hot3[0].get("self_us", 0) > 0:
        items = "；".join(f"`{_stack_cell(r['stack'])}` {_fmt(r['self_us'])}"
                          f"（{100.0 * r['self_us'] / gpu_total:.1f}%）" for r in hot3)
        bullets.append(f"- **self GPU 前三帧**：{items}。 → 这是真正「自己产生」GPU 时间的位置，"
                       f"优化动作应落在这里（inclusive 榜的第一名是根节点，无操作意义）。")
    if idle_rows:
        r = idle_rows[0]
        bullets.append(f"- **最大 idle 责任帧**：`{_stack_cell(r['stack'])}`，归属 {_fmt(r['idle_us'])}。")
    low = cs.get("conf_low", 0)
    if low:
        bullets.append(f"- **谨慎项**：{low:,} 个 kernel 只有低置信度归属（CUDA Graph replay / 缺 correlation / "
                       f"多 stream memcpy 等），已排除在 Top 排名之外，需要人工复核。")
    L.extend(bullets or ["（数据不足，无法给出结论）"])
    L.append("\n---\n")
    L.append("口径说明：inclusive = 该帧及其子树 kernel 的 GPU 时间之和；self = 只算直接归属于该帧的 kernel；"
             "op_overhead = cpu_op 开始到它内部 launch 事件结束的 CPU 时间；排队延迟 = kernel 开始执行时间 - "
             "对应 launch 事件时间（> 0 说明 GPU 侧排队）。")
    text = "\n".join(L) + "\n"
    Path(out_path).write_text(text, encoding="utf-8")
    return text
