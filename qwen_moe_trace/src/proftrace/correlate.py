"""异构事件关联：kernel -> cuda_runtime/driver -> cpu_op。

关联证据优先级
--------------
1. **correlation id**（CUPTI launch 关联）：kernel.args.correlation == runtime.args.correlation
2. **external id**（RecordFunction）：runtime.args['External id'] == cpu_op.args['External id']
3. **扫描线 / 时间戳重匹配**（兜底，用于 id 缺失或冲突）：
   - kernel 无 correlation 时：按 `queued`（CPU 入队时刻）在全局 launch 序列里找
     **未被占用**的最近前驱 launch；
   - runtime 无 external id 时：在同一 (pid,tid) 的 cpu_op 区间序列里找
     **包含**该时刻的最内层 op，退化为最近前驱。
每条边都带 match_method，便于审计"哪些链路是猜出来的"。
"""
from __future__ import annotations

from bisect import bisect_right
from array import array
from typing import Dict, List, Tuple

M_UNRESOLVED = 0
M_CORRELATION = 1
M_EXTERNAL_ID = 2
M_TIMESTAMP = 3
M_ENCLOSING = 4
M_NEAREST = 5

METHOD_NAMES = {M_UNRESOLVED: "unresolved", M_CORRELATION: "correlation",
                M_EXTERNAL_ID: "external_id", M_TIMESTAMP: "timestamp",
                M_ENCLOSING: "enclosing", M_NEAREST: "nearest"}


class Correlator:
    """把 kernel 链到 launch，再链到 cpu_op。"""

    __slots__ = ("model", "index", "window_us", "kn_rt", "kn_rt_m", "rt_op", "rt_op_m",
                 "stats")

    def __init__(self, model, index, window_us: float = 1e6) -> None:
        self.model = model
        self.index = index
        self.window_us = window_us
        self.stats: Dict[str, int] = {}

    # ------------------------------------------------------------ kernel -> rt
    def _link_kernels(self) -> None:
        model, index = self.model, self.index
        kn, rt = model.kn, model.rt
        n = kn.n
        self.kn_rt = array("i", [-1]) * n
        self.kn_rt_m = array("b", [M_UNRESOLVED]) * n
        corr2rt = index.corr2rt
        hit = 0
        for i in range(n):
            c = kn["corr"][i]
            j = corr2rt.get(c, -1) if c >= 0 else -1
            if j >= 0:
                self.kn_rt[i] = j
                self.kn_rt_m[i] = M_CORRELATION
                hit += 1
        self.stats["kernel_by_correlation"] = hit

        # 兜底：timestamp / queued 扫描线
        launches = index.rt_launches
        if not launches or hit == n:
            self.stats["kernel_by_timestamp"] = 0
            self.stats["kernel_unresolved"] = n - hit
            return
        used = set()
        for i in range(n):
            if self.kn_rt_m[i] == M_CORRELATION:
                j = self.kn_rt[i]
                c = rt["corr"][j]
                if c >= 0:
                    used.add(c)
        launch_ts = [rt["ts"][j] for j in launches]
        fb = 0
        for i in range(n):
            if self.kn_rt_m[i] != M_UNRESOLVED:
                continue
            q = kn["queued"][i]
            probe_ts = q if q > 0 else kn["ts"][i]
            k = bisect_right(launch_ts, probe_ts) - 1
            steps = 0
            while k >= 0 and steps < 64:
                j = launches[k]
                c = rt["corr"][j]
                gap = probe_ts - launch_ts[k]
                if gap > self.window_us:
                    break
                if c < 0 or c not in used:
                    self.kn_rt[i] = j
                    self.kn_rt_m[i] = M_TIMESTAMP
                    if c >= 0:
                        used.add(c)
                    fb += 1
                    break
                k -= 1
                steps += 1
        self.stats["kernel_by_timestamp"] = fb
        self.stats["kernel_unresolved"] = n - hit - fb

    # ------------------------------------------------------------ rt -> op
    def _link_runtimes(self) -> None:
        model, index = self.model, self.index
        rt, op = model.rt, model.op
        n = rt.n
        self.rt_op = array("i", [-1]) * n
        self.rt_op_m = array("b", [M_UNRESOLVED]) * n
        ext2op = index.ext2op
        op_ts: Dict[Tuple[int, int], List[float]] = {}

        def ts_list(key):
            got = op_ts.get(key)
            if got is None:
                got = [op["ts"][i] for i in index.op_by_tid[key]]
                op_ts[key] = got
            return got

        hit = 0
        for i in range(n):
            e = rt["ext"][i]
            j = ext2op.get(e, -1) if e >= 0 else -1
            if j >= 0:
                self.rt_op[i] = j
                self.rt_op_m[i] = M_EXTERNAL_ID
                hit += 1
        self.stats["runtime_by_external_id"] = hit

        enc = near = 0
        for i in range(n):
            if self.rt_op_m[i] != M_UNRESOLVED:
                continue
            key = (rt["pid"][i], rt["tid"][i])
            seq = index.op_by_tid.get(key)
            if not seq:
                continue
            tss = ts_list(key)
            k = bisect_right(tss, rt["ts"][i]) - 1
            best = -1
            steps = 0
            while k >= 0 and steps < 32:
                j = seq[k]
                end = op["ts"][j] + op["dur"][j]
                if op["ts"][j] <= rt["ts"][i] <= end:
                    best = j
                    self.rt_op_m[i] = M_ENCLOSING
                    enc += 1
                    break
                if best < 0 and op["dur"][j] > 0:
                    best = j  # 最近前驱候选
                if rt["ts"][i] - end > self.window_us:
                    break
                k -= 1
                steps += 1
            if self.rt_op_m[i] == M_UNRESOLVED and best >= 0:
                self.rt_op[i] = best
                self.rt_op_m[i] = M_NEAREST
                near += 1
        self.stats["runtime_by_enclosing"] = enc
        self.stats["runtime_by_nearest"] = near
        self.stats["runtime_unresolved"] = n - hit - enc - near

    def link(self):
        self._link_kernels()
        self._link_runtimes()
        return self

    def method_name(self, code: int) -> str:
        return METHOD_NAMES.get(code, "unknown")
