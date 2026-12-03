"""完整调用链组装：Python Function -> CPU Op -> CUDA Runtime/Driver -> GPU Kernel。

最难的一块是 **autograd 跨迭代错挂**：反向 op 跑在 autograd engine 线程上，它的
时间戳与下一轮迭代的前向 Python 栈重叠，按全局 ts 嵌套必然挂错。本模块按以下
顺序处理（每一步都只在 **同一 ProfilerStep 窗口** 内取值）：

0. **结构判定 fwd/bwd**：反向 op = 名字是 ``autograd::*`` / ``XxxBackwardN``，
   或落在某个 ``autograd::engine::evaluate_function:`` 图节点区间内，或所在
   线程根本没有 python_function 事件。其余才是前向 op。
1. **evaluate_function 继承**：引擎线程上 ``evaluate_function: XxxBackward0`` 是
   自动求导的图节点，包住该节点派生的所有 aten 反向 op。图节点先映射到前向 op，
   其内部 op 全部继承 —— 粒度最细、最可信的一级。
2. **LIFO 名字反查**：``XxxBackward0`` / ``aten::yyy`` 按逆序拓扑弹栈匹配前向 op。
3. **逆序拓扑插值**：名字匹配不上的图节点，用已匹配节点当锚点，在**同一 step 的
   前向序列**里按逆序拓扑插值定位（反向第 k 步 ≈ 前向倒数第 k 步）。
4. **live 栈**：op 自己的线程本身有 python_function 事件（例如主线程里的
   ``loss.backward()``）时，直接在该时刻解析，天然不会跨迭代。
5. **step 内钳制**：查询时刻被钳制在本 step 前向窗口的最后一个 op 上，
   绝不使用全局时间戳 —— 从根上杜绝挂到下一迭代。

> 关于 ``Fwd thread id``：原计划用它把反向 op 路由回前向线程，也用它切分前向/
> 反向。实测 PyTorch 2.9 的 kineto 输出里该字段取值只有 ``0`` / ``1``（不是线程
> 号），而且**被保存的反向图前向 op 也带这个字段** —— 两种用法都不成立，
> 因此 fwd/bwd 切分改用上面的结构判定（第 0 条），路由改用 1~5 级策略。
> 真实 trace 上的验证数据见 docs/VERIFICATION.md。
"""
from __future__ import annotations

import re
from array import array
from bisect import bisect_right
from typing import Dict, List, Tuple

from .correlate import (M_CORRELATION, M_ENCLOSING, M_EXTERNAL_ID, M_TIMESTAMP,
                        METHOD_NAMES, Correlator)
from .index import TraceIndex
from .schema import CAT_OP, TraceModel
from .stackcache import PyStackIndex, naive_resolve_many

P_UNRESOLVED = 0
P_PYTHON_STACK = 1
P_AUTOGRAD_DIRECT = 2
P_AUTOGRAD_LIFO = 3
P_AUTOGRAD_CLAMP = 4
P_REVERSE_ALIGN = 5
PY_METHOD_NAMES = {P_UNRESOLVED: "unresolved", P_PYTHON_STACK: "python_stack",
                   P_AUTOGRAD_DIRECT: "autograd_live", P_AUTOGRAD_LIFO: "autograd_lifo",
                   P_AUTOGRAD_CLAMP: "autograd_clamp", P_REVERSE_ALIGN: "autograd_align"}

CONF_LOW, CONF_MID, CONF_HIGH = 0, 1, 2
CONF_NAMES = {CONF_LOW: "low", CONF_MID: "mid", CONF_HIGH: "high"}

EF_PREFIX = "autograd::engine::evaluate_function:"
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_BACKWARD_NODE = re.compile(r"^[A-Za-z0-9_]*Backward\d*$")


def _camel_to_snake(s: str) -> str:
    return _CAMEL.sub("_", s).lower()


class Chains:
    """一条 trace 的全量调用链（列存，供导出/诊断复用）。"""

    __slots__ = ("model", "index", "py_index", "correlator", "op_py", "op_pym",
                 "kn_rt", "kn_rt_m", "kn_op", "kn_py", "kn_conf", "main_fwd",
                 "stats", "algo")

    def __init__(self, model: TraceModel, algo: str = "fast",
                 match_window_us: float = 1e6) -> None:
        self.model = model
        self.algo = algo
        self.index = TraceIndex(model)
        self.py_index = PyStackIndex(model)
        self.correlator = Correlator(model, self.index, match_window_us).link()
        self.stats = {}
        self._build_ops()
        self._apply_kernels()
        self._collect_stats()

    # ------------------------------------------------------------ op -> py
    def _build_ops(self) -> None:
        model, op = self.model, self.model.op
        n = op.n
        self.op_py = array("i", [-1]) * n
        self.op_pym = array("b", [P_UNRESOLVED]) * n
        py_groups = self.py_index.groups
        fwd_tids = set(py_groups)
        names = model.names
        order = sorted(range(n), key=lambda i: op["ts"][i])
        fwd: List[int] = []
        bwd: List[int] = []
        # 「是不是反向 op」必须靠结构判断：
        #   * 名字是 autograd::* / XxxBackwardN（图节点 / 引擎 API）
        #   * 落在某个 evaluate_function 图节点区间内部（引擎线程和主线程都要算）
        #   * 所在线程没有 python_function 事件（纯引擎工作线程）
        # 不能用 args["Fwd thread id"]：PyTorch 2.9 里被保存的反向图前向 op 也带这个
        # 字段，取值只有 0/1（不是线程号），按它切会把大量前向 op 误判成反向。
        ef_parent, ef_set = self._ef_containment()
        for i in order:
            if op["cat"][i] != CAT_OP:
                continue
            nm = names[op["name"][i]]
            tid = (op["pid"][i], op["tid"][i])
            if (nm.startswith("autograd::") or _BACKWARD_NODE.match(nm) is not None
                    or i in ef_parent or i in ef_set or tid not in fwd_tids):
                bwd.append(i)
            else:
                fwd.append(i)
        # clamp 的落点：拥有最多前向 op 的 python 线程
        per_tid: Dict[Tuple[int, int], int] = {}
        for i in fwd:
            k = (op["pid"][i], op["tid"][i])
            per_tid[k] = per_tid.get(k, 0) + 1
        if per_tid:
            self.main_fwd = max(per_tid.items(), key=lambda kv: kv[1])[0]
        elif py_groups:
            self.main_fwd = max(py_groups.items(), key=lambda kv: len(kv[1]))[0]
        else:
            self.main_fwd = (0, 0)
        keys = [(op["pid"][i], op["tid"][i]) for i in fwd]
        tss = [op["ts"][i] for i in fwd]
        if self.algo == "naive":
            got = naive_resolve_many(model, keys, tss)
        else:
            got = self.py_index.resolve_many(keys, tss)
        for i, p in zip(fwd, got):
            self.op_py[i] = p
            self.op_pym[i] = P_PYTHON_STACK if p >= 0 else P_UNRESOLVED
        self.stats["forward_ops"] = len(fwd)
        self.stats["backward_ops"] = len(bwd)
        self._attribute_backward(fwd, bwd, ef_parent, ef_set)

    def _ef_containment(self):
        """所有线程上的 ``evaluate_function:`` 图节点包含关系。

        返回 ``(ef_parent, ef_set)``：``ef_parent[i]`` = 包住 op i 的最内层图节点，
        ``ef_set`` = 图节点本身。这是「该 op 属于反向图」的结构化证据，主线程与
        引擎线程一视同仁（主线程调 ``loss.backward()`` 时引擎也会在主线程上跑图）。
        """
        op, names = self.model.op, self.model.names
        ef_parent: Dict[int, int] = {}
        ef_set = set()
        for _key, seq in self.index.op_by_tid.items():
            if len(seq) < 2:
                continue
            stack: List[int] = []
            for i in seq:
                ts = op["ts"][i]
                while stack and op["ts"][stack[-1]] + op["dur"][stack[-1]] <= ts:
                    stack.pop()
                for s in reversed(stack):
                    if names[op["name"][s]].startswith(EF_PREFIX):
                        ef_parent[i] = s
                        break
                if names[op["name"][i]].startswith(EF_PREFIX):
                    ef_set.add(i)
                stack.append(i)
        return ef_parent, ef_set

    # -------------------------------------------------------- autograd 修正
    def _forward_name_candidates(self, name: str) -> List[int]:
        """反向 op 名 -> 可能对应的前向 op 名 id（名字 LIFO 反查用）。"""
        pool = self.model.names
        out: List[int] = []

        def add(s: str) -> None:
            i = pool.find(s)
            if i >= 0:
                out.append(i)

        if name.startswith(EF_PREFIX):
            base = name[len(EF_PREFIX):].strip()
            for suf in ("Backward0", "Backward1", "Backward2", "Backward"):
                while base.endswith(suf):
                    base = base[: -len(suf)]
            snake = _camel_to_snake(base)
            for cand in ("aten::" + snake, "aten::_" + snake, "aten::" + snake + "_",
                         "aten::" + snake + ".default", "aten::" + snake + "_backward"):
                add(cand)
        else:
            add(name)
            if name.endswith(".default"):
                add(name[: -len(".default")])
            tail = name.split("::")[-1]
            for cand in ("aten::" + tail, "aten::_" + tail, "aten::" + tail + "_",
                         "aten::" + _camel_to_snake(tail)):
                add(cand)
        return out

    def _attribute_backward(self, fwd: List[int], bwd: List[int],
                            ef_parent: Dict[int, int], ef_set: set) -> None:
        """反向 op 的多级归属策略（见模块 docstring）。"""
        model, op, idx = self.model, self.model.op, self.index
        names = model.names
        for k in ("autograd_ef_inherit", "autograd_lifo", "autograd_live", "autograd_clamp",
              "autograd_align"):
            self.stats.setdefault(k, 0)
        if not bwd:
            return
        py_threads = set(self.py_index.groups)

        # ---- 1) 前向 op 的 (step, name) 桶，用于 LIFO 弹栈
        buckets: Dict[Tuple[int, int], List[int]] = {}
        fwd_ts_by_step: Dict[int, List[float]] = {}
        for i in fwd:
            step = idx.step_of(op["ts"][i])
            buckets.setdefault((step, op["name"][i]), []).append(i)
            fwd_ts_by_step.setdefault(step, []).append(op["ts"][i])
        for v in buckets.values():
            v.sort(key=lambda k: op["ts"][k])
        for v in fwd_ts_by_step.values():
            v.sort()
        # 每个 step 的前向 op 序列（已按 ts 升序）与其 rank，供逆序插值用
        fwd_by_step: Dict[int, List[int]] = {}
        for i in fwd:
            fwd_by_step.setdefault(idx.step_of(op["ts"][i]), []).append(i)
        fwd_rank: Dict[int, int] = {}
        for lst in fwd_by_step.values():
            for r, i in enumerate(lst):
                fwd_rank[i] = r

        def _clamp_ts(i: int) -> float:
            """把时刻钳制在本 step 前向窗口内（绝不用全局 ts）。"""
            step = idx.step_of(op["ts"][i])
            lst = fwd_ts_by_step.get(step)
            if lst:
                return lst[-1]
            if step >= 0 and idx.steps:
                return idx.steps[step][1]
            return op["ts"][i]

        def _clamp_batch(items: List[int], pym: int) -> int:
            if not items:
                return 0
            keys = [self.main_fwd] * len(items)
            tss = [_clamp_ts(i) for i in items]
            got = self.py_index.resolve_many(keys, tss)
            n = 0
            for i, p in zip(items, got):
                self.op_py[i] = p
                if p >= 0:
                    self.op_pym[i] = pym
                    n += 1
            return n

        # ---- 1) 名字 LIFO（图节点优先，按时序处理保证逆序拓扑）
        lifo = 0
        lifo_match: Dict[int, int] = {}
        for i in bwd:
            if i in ef_parent and i not in ef_set:
                continue                      # 由所属图节点继承，先不处理
            step = idx.step_of(op["ts"][i])
            matched = -1
            for nid in self._forward_name_candidates(names[op["name"][i]]):
                lst = buckets.get((step, nid))
                if lst:
                    matched = lst.pop()
                    break
            if matched >= 0 and self.op_py[matched] >= 0:
                self.op_py[i] = self.op_py[matched]
                self.op_pym[i] = P_AUTOGRAD_LIFO
                lifo_match[i] = matched
                lifo += 1
        self.stats["autograd_lifo"] = lifo

        # ---- 1b) 逆序拓扑 rank 插值：
        # 名字没匹配上的图节点用"已匹配节点"做锚点，在其所属 step 的前向序列里
        # 按逆序拓扑线性插值定位（反向第 k 步 ≈ 前向倒数第 k 步）。
        # 这一步把"未匹配"从"全塌到 step 最后一个前向 op"变成"沿前向时间轴铺开"。
        aligned = 0
        node_seq: Dict[int, List[int]] = {}
        for i in bwd:
            if i in ef_parent and i not in ef_set:
                continue                      # 子 op 由父节点继承
            if (op["pid"][i], op["tid"][i]) in py_threads and i not in ef_set:
                continue                      # 主线程上的非图节点 bwd op 走 live 栈
            node_seq.setdefault(idx.step_of(op["ts"][i]), []).append(i)
        for step, nodes in node_seq.items():
            seq = fwd_by_step.get(step)
            if not seq or len(nodes) < 2:
                continue
            anchors = [(pos, fwd_rank[m])
                       for pos, i in enumerate(nodes)
                       for m in (lifo_match.get(i, -1),)
                       if m >= 0 and m in fwd_rank]
            if len(anchors) < 2:
                continue
            anchors.sort()
            apos = [a[0] for a in anchors]
            slope_default = -len(seq) / max(1, len(nodes))
            last = len(seq) - 1
            for pos, i in enumerate(nodes):
                if self.op_py[i] >= 0:
                    continue
                k = bisect_right(apos, pos)
                if k == 0:
                    p0, r0 = anchors[0]
                    r = r0 + (pos - p0) * slope_default
                elif k >= len(anchors):
                    p0, r0 = anchors[-1]
                    r = r0 + (pos - p0) * slope_default
                else:
                    p0, r0 = anchors[k - 1]
                    p1, r1 = anchors[k]
                    r = r0 + (r1 - r0) * (pos - p0) / max(1e-9, (p1 - p0))
                j = seq[min(last, max(0, int(round(r))))]
                if self.op_py[j] >= 0:
                    self.op_py[i] = self.op_py[j]
                    self.op_pym[i] = P_REVERSE_ALIGN
                    aligned += 1
        self.stats["autograd_align"] = aligned

        # ---- 0) 图节点内部 op 继承图节点的归属
        inherit = 0
        for i in bwd:
            p = ef_parent.get(i)
            if p is None or self.op_py[i] >= 0:
                continue
            if self.op_py[p] >= 0:
                self.op_py[i] = self.op_py[p]
                self.op_pym[i] = self.op_pym[p]
                inherit += 1
        self.stats["autograd_ef_inherit"] = inherit

        # ---- 2) 自身线程有 python 事件：直接在该时刻解析（不会跨迭代）
        live_q = [(i, (op["pid"][i], op["tid"][i]), op["ts"][i])
                  for i in bwd
                  if self.op_py[i] < 0 and (op["pid"][i], op["tid"][i]) in py_threads]
        live = 0
        if live_q:
            got = self.py_index.resolve_many([q[1] for q in live_q], [q[2] for q in live_q])
            for (i, _k, _t), p in zip(live_q, got):
                if p >= 0:
                    self.op_py[i] = p
                    self.op_pym[i] = P_AUTOGRAD_DIRECT
                    live += 1
        self.stats["autograd_live"] = live

        # ---- 3) 兜底：step 内钳制
        rest = [i for i in bwd if self.op_py[i] < 0]
        self.stats["autograd_clamp"] = _clamp_batch(rest, P_AUTOGRAD_CLAMP) + \
            sum(1 for i in rest if self.op_py[i] < 0)

    # ---------------------------------------------------------- kernel 链
    def _apply_kernels(self) -> None:
        kn = self.model.kn
        corr = self.correlator
        n = kn.n
        self.kn_rt = corr.kn_rt
        self.kn_rt_m = corr.kn_rt_m
        self.kn_op = array("i", [-1]) * n
        self.kn_py = array("i", [-1]) * n
        self.kn_conf = array("b", [CONF_LOW]) * n
        rt_op, rt_op_m = corr.rt_op, corr.rt_op_m
        op_py, op_pym = self.op_py, self.op_pym
        for i in range(n):
            j = self.kn_rt[i]
            if j < 0:
                continue
            o = rt_op[j]
            if o < 0:
                continue
            self.kn_op[i] = o
            self.kn_py[i] = op_py[o]
            if self.kn_rt_m[i] == M_CORRELATION and rt_op_m[j] == M_EXTERNAL_ID:
                conf = CONF_HIGH if op_pym[o] == P_PYTHON_STACK else CONF_MID
            elif (self.kn_rt_m[i] in (M_CORRELATION, M_TIMESTAMP)
                  and rt_op_m[j] in (M_EXTERNAL_ID, M_ENCLOSING)):
                conf = CONF_MID
            else:
                conf = CONF_LOW
            self.kn_conf[i] = conf

    def _collect_stats(self) -> None:
        self.stats.update(self.correlator.stats)
        n = self.model.kn.n
        by_conf = [0, 0, 0]
        for i in range(n):
            by_conf[self.kn_conf[i]] += 1
        self.stats["kernels"] = n
        self.stats["conf_high"] = by_conf[CONF_HIGH]
        self.stats["conf_mid"] = by_conf[CONF_MID]
        self.stats["conf_low"] = by_conf[CONF_LOW]
        resolved = sum(1 for i in range(n) if self.kn_py[i] >= 0)
        self.stats["kernels_with_python_stack"] = resolved
        self.stats["kernels_unresolved"] = n - resolved
        # GPU 时间加权的归属方式（比 kernel 计数更能反映报告质量）
        kn = self.model.kn
        gpu_by_pym: Dict[str, float] = {}
        gpu_by_conf: Dict[str, float] = {}
        for i in range(n):
            d = kn["dur"][i]
            o = self.kn_op[i]
            m = PY_METHOD_NAMES.get(self.op_pym[o], "unresolved") if o >= 0 else "unlinked"
            gpu_by_pym[m] = gpu_by_pym.get(m, 0.0) + d
            c = CONF_NAMES[self.kn_conf[i]]
            gpu_by_conf[c] = gpu_by_conf.get(c, 0.0) + d
        self.stats["gpu_by_pym"] = gpu_by_pym
        self.stats["gpu_by_conf"] = gpu_by_conf

    # ------------------------------------------------------------- 查询接口
    def kernel_stack(self, i: int) -> Tuple[str, ...]:
        """kernel 归属的 Python 调用链（根 -> 叶子）。"""
        return self.py_index.chain(self.kn_py[i])

    def kernel_chain(self, i: int) -> Tuple[str, ...]:
        """完整四跳：Python 栈 + CPU Op + Runtime/Driver + Kernel。"""
        model = self.model
        parts: List[str] = list(self.kernel_stack(i))
        o = self.kn_op[i]
        if o >= 0:
            parts.append(model.names[model.op["name"][o]])
        j = self.kn_rt[i]
        if j >= 0:
            parts.append(model.names[model.rt["name"][j]])
        parts.append(model.names[model.kn["name"][i]])
        return tuple(parts)

    def launch_latency(self, i: int) -> float:
        """kernel 排队延迟：GPU 开始执行 - CPU 发起 launch。"""
        j = self.kn_rt[i]
        if j < 0:
            return -1.0
        return self.model.kn["ts"][i] - self.model.rt["ts"][j]

    def op_overhead(self, i: int) -> float:
        """CPU Op 在真正 launch 之前花掉的调度时间。"""
        o, j = self.kn_op[i], self.kn_rt[i]
        if o < 0 or j < 0:
            return -1.0
        rt = self.model.rt
        return rt["ts"][j] + rt["dur"][j] - self.model.op["ts"][o]

    def methods(self, i: int) -> Tuple[str, str, str]:
        o, j = self.kn_op[i], self.kn_rt[i]
        return (METHOD_NAMES.get(self.kn_rt_m[i], "?"),
                METHOD_NAMES.get(self.correlator.rt_op_m[j], "unresolved") if j >= 0 else "-",
                PY_METHOD_NAMES.get(self.op_pym[o], "unresolved") if o >= 0 else "-")
