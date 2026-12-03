"""Python 调用栈扫描线 + 时间戳缓存（本工具的性能核心）。

问题
----
kineto 的 chrome trace 里 **cpu_op 不带 python 栈**（实测 torch 2.9.1，即使
with_stack=True，cpu_op.args 也没有 'stack'），只有 python_function 事件带
`Python id` / `Python parent id`。因此每条 cpu_op / kernel 的 Python 栈必须靠
"时间区间包含关系"自己算。

朴素做法：对每条 op 遍历全部 python_function 事件 = O(M×N)。
400 MB trace 上这就是 1.6 小时的来源。

本模块做法
----------
1. 每个 (pid, tid) 上的 python_function 按 (ts↑, dur↓) 排序，得到括号序列；
2. 查询按 ts 升序批量推进游标（扫描线），每个 python_function 只被 push/pop 一次；
3. 栈内容按 `Python id` 的父子关系记忆化：chain(n) = chain(parent) + (name,)，
   每个节点只拼接一次；查询只返回 innermost 节点的下标（int），
   导出时才取缓存好的字符串链；
4. 批量接口 `resolve_many` 保证同一线程的查询单调推进 = 摊还 O(1)/query。

复杂度：O(P log P + N log N)，P = python_function 数，N = 查询数。
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


class PyStackIndex:
    """按 (pid, tid) 建索引，回答 "ts 时刻最内层 python_function 是谁"。"""

    __slots__ = ("model", "groups", "_by_pyid", "_chains", "_stack_hits")

    def __init__(self, model) -> None:
        self.model = model
        py = model.py
        groups: Dict[Tuple[int, int], List[int]] = {}
        pid_c, tid_c, ts_c, dur_c = py["pid"], py["tid"], py["ts"], py["dur"]
        for i in range(py.n):
            groups.setdefault((pid_c[i], tid_c[i]), []).append(i)
        for g in groups.values():
            g.sort(key=lambda i: (ts_c[i], -dur_c[i]))
        self.groups = groups
        self._by_pyid = {py["py_id"][i]: i for i in range(py.n) if py["py_id"][i] >= 0}
        self._chains: Dict[int, Tuple[str, ...]] = {}
        self._stack_hits = 0

    # -------------------------------------------------------------- 栈内容
    def chain(self, i: int) -> Tuple[str, ...]:
        """返回 python_function 下标 i 的完整调用链（根 -> i），记忆化。"""
        if i < 0:
            return ()
        got = self._chains.get(i)
        if got is not None:
            return got
        py = self.model.py
        names = self.model.names
        pending: List[int] = []
        cur = i
        guard = 0
        while cur >= 0 and cur not in self._chains:
            pending.append(cur)
            p = py["parent"][cur]
            cur = self._by_pyid.get(p, -1) if p >= 0 else -1
            guard += 1
            if guard > 8192:  # 防御：损坏的 parent 环路
                cur = -1
                break
        base: Tuple[str, ...] = self._chains[cur] if cur >= 0 else ()
        for idx in reversed(pending):
            base = base + (names[py["name"][idx]],)
            self._chains[idx] = base
        return self._chains.get(i, base)

    def chain_text(self, i: int, sep: str = ";") -> str:
        return sep.join(self.chain(i))

    # -------------------------------------------------------------- 定位
    def resolve(self, pid: int, tid: int, ts: float) -> int:
        return self.resolve_many([(pid, tid)], [ts])[0]

    def resolve_many(self, keys: Sequence[Tuple[int, int]], tss: Sequence[float]) -> List[int]:
        """批量定位：对每个 (pid,tid,ts) 给出 innermost python_function 下标，-1 表示无。

        同一线程的查询会被排序后单调推进，因此整体 O(P + N)。
        """
        out = [-1] * len(tss)
        if not tss:
            return out
        by_thread: Dict[Tuple[int, int], List[int]] = {}
        for qi, key in enumerate(keys):
            if key in self.groups:
                by_thread.setdefault(key, []).append(qi)
        py = self.model.py
        ts_c, dur_c = py["ts"], py["dur"]
        for key, qidx in by_thread.items():
            qidx.sort(key=lambda q: tss[q])
            g = self.groups[key]
            n = len(g)
            stack: List[int] = []
            pos = 0
            for qi in qidx:
                ts = tss[qi]
                while pos < n:
                    i = g[pos]
                    s = ts_c[i]
                    if s > ts:
                        break
                    while stack and ts_c[stack[-1]] + dur_c[stack[-1]] <= s:
                        stack.pop()
                    stack.append(i)
                    pos += 1
                    self._stack_hits += 1
                while stack and ts_c[stack[-1]] + dur_c[stack[-1]] <= ts:
                    stack.pop()
                out[qi] = stack[-1] if stack else -1
        return out

    # -------------------------------------------------------------- 统计
    def stats(self) -> Dict[str, int]:
        return {"threads": len(self.groups), "py_events": self.model.py.n,
                "chain_nodes": len(self._chains), "sweep_steps": self._stack_hits}


def naive_resolve_many(model, keys, tss):
    """O(M×N) 朴素实现：每个查询全量扫一遍 python_function 事件。

    仅用于 benchmark 复现 "1.6 小时 → 10 秒" 的对照，不参与生产路径。
    """
    out = [-1] * len(tss)
    py = model.py
    order = sorted(range(py.n), key=lambda i: (py["tid"][i], py["pid"][i], py["ts"][i]))
    for qi, (key, ts) in enumerate(zip(keys, tss)):
        best = -1
        best_span = None
        pid, tid = key
        for i in order:
            if py["tid"][i] != tid or py["pid"][i] != pid:
                continue
            s = py["ts"][i]
            e = s + py["dur"][i]
            if s <= ts <= e:
                if best_span is None or (s, e) >= best_span:
                    best_span = (s, e)
                    best = i
        out[qi] = best
    return out
