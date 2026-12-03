"""各类 id / 时间线的索引。

提供三条精确关联通路所需的数据结构：
    correlation  : cuda_runtime/driver -> kernel（CUPTI 的 launch 关联 id）
    external id  : cuda_runtime        -> cpu_op  （RecordFunction 的 external id）
    python id    : python_function 父子树（Python id / Python parent id）

再加两条时间线索引作为兜底：同一 (pid,tid) 的 op 区间序列、同一 (device,stream)
的 launch 序列。
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from .schema import CAT_OP, CAT_RT, CAT_UA, TraceModel


class TraceIndex:
    __slots__ = ("model", "corr2rt", "ext2op", "op_by_tid", "rt_by_tid", "rt_launches",
                 "steps", "step_names", "_step_starts", "dup_corr", "dup_ext")

    def __init__(self, model: TraceModel) -> None:
        self.model = model
        rt, op = model.rt, model.op
        # correlation -> runtime 下标（同值多条时保留 External id 有效的那条）
        corr2rt: Dict[int, int] = {}
        dup_corr = 0
        for i in range(rt.n):
            c = rt["corr"][i]
            if c < 0:
                continue
            j = corr2rt.get(c)
            if j is None:
                corr2rt[c] = i
            else:
                dup_corr += 1
                if rt["ext"][j] < 0 <= rt["ext"][i]:
                    corr2rt[c] = i
        self.corr2rt = corr2rt
        self.dup_corr = dup_corr

        # external id -> cpu_op 下标
        ext2op: Dict[int, int] = {}
        dup_ext = 0
        for i in range(op.n):
            if op["cat"][i] not in (CAT_OP, CAT_UA):
                continue
            e = op["ext"][i]
            if e < 0:
                continue
            if e in ext2op:
                dup_ext += 1
            else:
                ext2op[e] = i
        self.ext2op = ext2op
        self.dup_ext = dup_ext

        # (pid,tid) -> op 下标序列（按 ts, -dur 排序）
        op_by_tid: Dict[Tuple[int, int], List[int]] = {}
        for i in range(op.n):
            op_by_tid.setdefault((op["pid"][i], op["tid"][i]), []).append(i)
        key = lambda i: (op["ts"][i], -op["dur"][i])
        for v in op_by_tid.values():
            v.sort(key=key)
        self.op_by_tid = op_by_tid

        # (pid,tid) -> runtime 下标序列（按 ts 排序）
        rt_by_tid: Dict[Tuple[int, int], List[int]] = {}
        for i in range(rt.n):
            rt_by_tid.setdefault((rt["pid"][i], rt["tid"][i]), []).append(i)
        for v in rt_by_tid.values():
            v.sort(key=lambda i: rt["ts"][i])
        self.rt_by_tid = rt_by_tid

        # 全局 launch 序列（timestamp 兜底用）：kernel 的 pid 恒为 0，只有 device/stream，
        # 不能按 pid 分组，所以按 ts 全局排序后做最近前驱匹配。
        launches = [i for i in range(rt.n) if not rt["driver"][i]]
        launches.sort(key=lambda i: rt["ts"][i])
        self.rt_launches = launches

        # ProfilerStep#N 窗口。注意：kineto 会为同一个 ProfilerStep 输出两条事件
        # （主线程上的长事件 + 伪线程上的 ~2us 影子事件），必须按名字去重取最长，
        # 否则影子事件会把后续时刻的 step 查找全部打回 -1。
        best: Dict[str, Tuple[float, float, int]] = {}
        for i in range(op.n):
            nm = model.names[op["name"][i]]
            if not nm.startswith("ProfilerStep"):
                continue
            s0 = op["ts"][i]
            e0 = s0 + op["dur"][i]
            cur = best.get(nm)
            if cur is None or (e0 - s0) > (cur[1] - cur[0]):
                best[nm] = (s0, e0, i)
        self.steps = sorted(best.values())
        self.step_names = [model.names[op["name"][t[2]]] for t in self.steps]
        self._step_starts = [t[0] for t in self.steps]

    # ------------------------------------------------------------------ 查询
    def step_of(self, ts: float) -> int:
        """返回 ts 落在第几个 ProfilerStep 窗口（-1 = 不在任何窗口）。O(log n)。"""
        if not self.steps:
            return -1
        from bisect import bisect_right
        k = bisect_right(self._step_starts, ts) - 1
        if k < 0:
            return -1
        s, e, _ = self.steps[k]
        return k if ts <= e else -1

    def step_name(self, k: int) -> str:
        return self.step_names[k] if 0 <= k < len(self.step_names) else str(k)

    def steps_table(self) -> List[Tuple[float, float, int]]:
        return self.steps

    def stats(self) -> Dict[str, int]:
        return {"corr_entries": len(self.corr2rt), "ext_entries": len(self.ext2op),
                "dup_correlation": self.dup_corr, "dup_external_id": self.dup_ext,
                "op_threads": len(self.op_by_tid), "steps": len(self.steps)}
