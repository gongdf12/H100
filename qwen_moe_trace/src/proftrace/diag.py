"""诊断层：把调用链变成可执行的性能结论。

回答四个问题（缺一不算"定位成功"）：
    1. 谁：哪个 Python function / 模块（inclusive + self 两种口径）
    2. 多少：GPU 时间、kernel 数、CPU 调度开销、启动延迟
    3. 为什么：kernel storm（< 5us 的碎片 kernel）、launch 间隙、GPU idle
    4. 改哪里：按帧聚合的 kernel 形态（grid/block/occupancy）与建议
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Tuple

STORM_US = 5.0


def _merge(intervals: List[Tuple[float, float]]) -> Tuple[float, List[Tuple[float, float]]]:
    """合并区间，返回 (总覆盖时长, 合并后的区间列表)。"""
    if not intervals:
        return 0.0, []
    intervals.sort()
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    total = sum(e - s for s, e in merged)
    return total, [(s, e) for s, e in merged]


class Diagnostics:
    __slots__ = ("model", "chains", "frames", "steps", "unresolved", "_frame_rows")

    def __init__(self, model, chains) -> None:
        self.model = model
        self.chains = chains
        self.frames = self._aggregate_frames()
        self.steps = self._analyze_steps()

    # ------------------------------------------------------------ Python 帧聚合
    def _aggregate_frames(self) -> Dict[Tuple[str, ...], Dict]:
        model, chains = self.model, self.chains
        kn = model.kn
        frames: Dict[Tuple[str, ...], Dict] = {}
        unresolved = 0
        for i in range(kn.n):
            stack = chains.kernel_stack(i)
            if not stack:
                unresolved += 1
                stack = ("<unresolved>",)
            dur = kn["dur"][i]
            lat = chains.launch_latency(i)
            ovh = chains.op_overhead(i)
            for d in range(1, len(stack) + 1):
                key = stack[:d]
                f = frames.get(key)
                if f is None:
                    f = frames[key] = {"gpu_us": 0.0, "count": 0, "self_us": 0.0,
                                      "storm": 0, "launch_lat_us": 0.0, "op_overhead_us": 0.0,
                                      "kernel_names": Counter(), "frames_depth": d}
                f["gpu_us"] += dur
                f["count"] += 1
                if lat > 0:
                    f["launch_lat_us"] += lat
                if ovh > 0:
                    f["op_overhead_us"] += ovh
                if dur < STORM_US:
                    f["storm"] += 1
            leaf = frames[stack]
            leaf["self_us"] += dur
            if len(leaf["kernel_names"]) < 64:
                leaf["kernel_names"][model.names[kn["name"][i]]] += 1
        self.unresolved = unresolved
        return frames

    def top_frames(self, n: int = 15, by: str = "gpu_us", min_count: int = 1,
                   min_depth: int = 1, collapse: bool = True) -> List[Dict]:
        """按 by 指标排序取 Top-N。

        collapse=True 时折叠"直通帧"：如果某帧与它唯一的子帧 (count, by) 完全相同，
        说明这一层栈没有任何分支/额外开销，只保留更具体的子帧 —— 否则报告里会出现
        十几行只差一个栈层的重复条目。
        """
        rows = [{"stack": k, "depth": len(k), **{kk: vv for kk, vv in v.items() if kk != "kernel_names"},
                 "kernels": v["kernel_names"].most_common(3)}
                for k, v in self.frames.items()
                if v["count"] >= min_count and len(k) >= min_depth]
        if collapse:
            keep = {r["stack"] for r in rows}
            drop = set()
            for r in rows:
                k = r["stack"]
                if len(k) < 2:
                    continue
                par = self.frames.get(k[:-1])
                if par is not None and par["count"] == r["count"]                         and abs(par.get(by, 0.0) - r.get(by, 0.0)) < 1e-9:
                    drop.add(k[:-1])          # 父帧是直通帧 → 丢掉父帧
            if len(keep) - len(drop) >= max(1, n // 3):
                rows = [r for r in rows if r["stack"] not in drop]
        rows.sort(key=lambda r: -r.get(by, 0.0))
        return rows[:n]

    # ------------------------------------------------------------ 迭代与 GPU idle
    def _analyze_steps(self) -> List[Dict]:
        model, chains, index = self.model, self.chains, self.chains.index
        kn = model.kn
        steps = index.steps_table()
        if not steps:
            return []
        kn_ts = kn["ts"]
        kn_dur = kn["dur"]
        out: List[Dict] = []
        # 全局按 ts 排序的 kernel 下标，扫描线切窗口
        order = sorted(range(kn.n), key=lambda i: kn_ts[i])
        starts = [kn_ts[i] for i in order]
        from bisect import bisect_left, bisect_right
        gap_queries: List[Tuple[int, float, Tuple[int, int]]] = []
        for sidx, (s, e, _op) in enumerate(steps):
            lo = bisect_left(starts, s)
            hi = bisect_right(starts, e)
            idxs = [i for i in order[lo:hi] if kn_ts[i] + kn_dur[i] <= e + 1e-6]
            total, merged = _merge([(kn_ts[i], kn_ts[i] + kn_dur[i]) for i in idxs])
            busy = total
            row = {"step": sidx, "start": s, "dur": e - s, "gpu_busy": busy,
                   "idle": max(0.0, (e - s) - busy), "kernels": len(idxs),
                   "kernels_storm": sum(1 for i in idxs if kn_dur[i] < STORM_US)}
            row["idle_pct"] = 100.0 * row["idle"] / row["dur"] if row["dur"] > 0 else 0.0
            row["util_pct"] = 100.0 - row["idle_pct"]
            # 间隙归因：找 gap 之后第一个 kernel 的发起线程上的 Python 栈
            gaps = []
            prev = s
            for a, b in merged:
                if a - prev > 1.0:  # > 1us 才算有意义的间隙
                    gaps.append((prev, a))
                prev = b
            if e - prev > 1.0:
                gaps.append((prev, e))
            row["gaps"] = len(gaps)
            for gs, ge in gaps:
                dur = ge - gs
                if dur < 2.0:
                    continue
                # 二分找 gap 之后第一个 kernel（O(log n)，不能线性扫）
                pos = bisect_left(starts, gs)
                if pos < len(order):
                    k = order[pos]
                    # 直接用该 kernel 的调用链：反向阶段的 idle 归因必须落到 autograd
                    # 反查出来的栈上（引擎线程没有 python_function 事件，按线程查不到）
                    stack = chains.kernel_stack(k)
                    if stack:
                        self._add_idle(stack, dur)
                        continue
                    rt = chains.kn_rt[k]
                    key = ((model.rt["pid"][rt], model.rt["tid"][rt]) if rt >= 0
                           else chains.main_fwd)
                else:
                    key = chains.main_fwd
                gap_queries.append((len(out), dur, key, gs))
            out.append(row)
        if gap_queries:
            keys = [q[2] for q in gap_queries]
            tss = [q[3] for q in gap_queries]
            got = chains.py_index.resolve_many(keys, tss)
            for (_sidx, dur, _k, _ts), p in zip(gap_queries, got):
                self._add_idle(chains.py_index.chain(p) or ("<unresolved>",), dur)
        return out

    def _add_idle(self, stack, dur: float) -> None:
        for d in range(1, len(stack) + 1):
            key = stack[:d]
            f = self.frames.get(key)
            if f is None:
                f = self.frames[key] = {"gpu_us": 0.0, "count": 0, "self_us": 0.0,
                                        "storm": 0, "launch_lat_us": 0.0,
                                        "op_overhead_us": 0.0, "kernel_names": Counter(),
                                        "frames_depth": d}
            f["idle_us"] = f.get("idle_us", 0.0) + dur

    # ------------------------------------------------------------ kernel 汇总
    def kernel_table(self) -> List[Dict]:
        model, chains = self.model, self.chains
        kn = model.kn
        acc: Dict[str, Dict] = {}
        for i in range(kn.n):
            name = model.names[kn["name"][i]]
            row = acc.get(name)
            if row is None:
                row = acc[name] = {"name": name, "count": 0, "gpu_us": 0.0, "max_us": 0.0,
                                  "grid": kn["grid"][i], "block": kn["block"][i],
                                  "occ": kn["occ"][i], "lat_us": 0.0, "stack": chains.kernel_stack(i)}
            dur = kn["dur"][i]
            row["count"] += 1
            row["gpu_us"] += dur
            row["max_us"] = max(row["max_us"], dur)
            lat = chains.launch_latency(i)
            if lat > 0:
                row["lat_us"] += lat
        rows = list(acc.values())
        for r in rows:
            r["avg_us"] = r["gpu_us"] / r["count"] if r["count"] else 0.0
            r["lat_us"] = r["lat_us"] / r["count"] if r["count"] else 0.0
            r["storm"] = 1 if r["avg_us"] < STORM_US else 0
        rows.sort(key=lambda r: -r["gpu_us"])
        return rows

    # ------------------------------------------------------------ 结论
    def summary(self) -> Dict:
        model, chains = self.model, self.chains
        total_gpu = sum(kn_d for kn_d in model.kn["dur"])
        total_wall = 0.0
        if model.kn.n:
            total_wall = (max(model.kn["ts"][i] + model.kn["dur"][i] for i in range(model.kn.n))
                          - min(model.kn["ts"][i] for i in range(model.kn.n)))
        step_rows = self.steps
        avg_util = (sum(r["util_pct"] for r in step_rows) / len(step_rows)) if step_rows else None
        return {"events": model.n_events, "kernels": model.kn.n,
                "gpu_total_us": total_gpu, "gpu_span_us": total_wall,
                "unresolved_kernels": self.unresolved,
                "coverage": (1.0 - self.unresolved / model.kn.n) if model.kn.n else 1.0,
                "steps": len(step_rows), "avg_step_util_pct": avg_util,
                "frames": len(self.frames), "chain_stats": chains.stats}
