"""事件列存（column store）：用 ``array`` 存每个字段，压住 GB 级 trace 的内存。

13.8M events 的经验值：
    dict 方式       ~ 20 GB  （json.load 基线，3.5 GB 文件）
    对象/元组方式   ~ 2.5 GB
    本模块列存      ~ 0.7 GB
"""
from __future__ import annotations

from array import array
from typing import Dict, Optional, Tuple

# 事件类别（kineto 的 cat 归一化后）
CAT_PY = 1      # python_function
CAT_OP = 2      # cpu_op
CAT_UA = 3      # user_annotation（ProfilerStep#N 等）
CAT_RT = 4      # cuda_runtime
CAT_DRV = 5     # cuda_driver
CAT_KN = 6      # kernel
CAT_MEM = 7     # gpu_memcpy / gpu_memset
CAT_FLOW = 8    # ac2g / fwdbwd 等 flow 事件
CAT_META = 9    # ph == 'M'
CAT_OTHER = 10  # overhead / Trace / 未知

_CAT_ALIASES = {
    "python_function": CAT_PY,
    "cpu_op": CAT_OP,
    "user_annotation": CAT_UA,
    "gpu_user_annotation": CAT_UA,
    "cuda_runtime": CAT_RT,
    "CudaRuntime": CAT_RT,
    "cuda_driver": CAT_DRV,
    "CudaDriver": CAT_DRV,
    "kernel": CAT_KN,
    "Kernel": CAT_KN,
    "gpu_memcpy": CAT_MEM,
    "gpu_memset": CAT_MEM,
    "Memcpy": CAT_MEM,
    "Memset": CAT_MEM,
    "ac2g": CAT_FLOW,
    "fwdbwd": CAT_FLOW,
    "overhead": CAT_OTHER,
    "Trace": CAT_OTHER,
}


def _int(v, default: int = -1) -> int:
    """kineto 里 pid/tid 可能是字符串（如 'PyTorch Profiler'），一律容错。"""
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def cat_id(cat: Optional[str], ph: Optional[str]) -> int:
    if ph == "M":
        return CAT_META
    if ph in ("s", "f"):
        return CAT_FLOW
    return _CAT_ALIASES.get(cat or "", CAT_OTHER)


class NamePool:
    """事件名去重（13.8M 事件里 name 重复率极高）。"""

    __slots__ = ("_names", "_ids")

    def __init__(self) -> None:
        self._names: list[str] = []
        self._ids: Dict[str, int] = {}

    def intern(self, s: str) -> int:
        i = self._ids.get(s)
        if i is None:
            i = len(self._names)
            self._ids[s] = i
            self._names.append(s)
        return i

    def find(self, s: str) -> int:
        return self._ids.get(s, -1)

    def __len__(self) -> int:
        return len(self._names)

    def __getitem__(self, i: int) -> str:
        return self._names[i]


class _Table:
    """同构事件列存：每个列是一个 ``array``，append 走 C 层，比对象快且省内存。"""

    __slots__ = ("cols", "n")

    def __init__(self, spec: Dict[str, str]) -> None:
        self.cols = {k: array(t) for k, t in spec.items()}
        self.n = 0

    def __getitem__(self, key: str) -> array:
        return self.cols[key]

    def append(self, *vals) -> int:
        i = 0
        for col in self.cols.values():
            col.append(vals[i])
            i += 1
        self.n += 1
        return self.n - 1


_D = "d"
_Q = "q"
_I = "i"


class TraceModel:
    """解析后的 trace 骨架：只保留分析必需字段。"""

    __slots__ = ("names", "py", "op", "rt", "kn", "flows", "meta_names", "meta", "n_events")

    def __init__(self) -> None:
        self.names = NamePool()
        # python_function
        self.py = _Table({"ts": _D, "dur": _D, "tid": _Q, "pid": _Q, "name": _I,
                          "py_id": _Q, "parent": _Q, "idx": _Q})
        # cpu_op + user_annotation（cat 列区分）
        self.op = _Table({"ts": _D, "dur": _D, "tid": _Q, "pid": _Q, "name": _I,
                          "ext": _Q, "rf": _Q, "seq": _Q, "fwd_tid": _Q, "cat": _I, "idx": _Q})
        # cuda_runtime / cuda_driver
        self.rt = _Table({"ts": _D, "dur": _D, "tid": _Q, "pid": _Q, "name": _I,
                          "ext": _Q, "corr": _Q, "driver": _I, "idx": _Q})
        # kernel / gpu_memcpy / gpu_memset
        self.kn = _Table({"ts": _D, "dur": _D, "tid": _Q, "pid": _Q, "name": _I,
                          "ext": _Q, "corr": _Q, "stream": _Q, "device": _Q, "queued": _D,
                          "grid": _Q, "block": _Q, "regs": _Q, "occ": _D, "mem": _I, "idx": _Q})
        self.flows: list = []  # (flow_id, cat_id, ts, bp)
        self.meta_names: Dict[Tuple[str, str, str], str] = {}
        self.meta: Dict = {}
        self.n_events = 0

    def summary(self) -> Dict[str, int]:
        return {"python_function": self.py.n, "cpu_op+user_annotation": self.op.n,
                "runtime+driver": self.rt.n, "kernel+mem": self.kn.n,
                "flow": len(self.flows), "total": self.n_events}


def add_raw(model: TraceModel, ev: dict) -> int:
    """把一条原始事件塞进列存；返回归一化后的类别。"""
    model.n_events += 1
    ph = ev.get("ph")
    cat = cat_id(ev.get("cat"), ph)
    name = ev.get("name") or ""
    if cat == CAT_META:
        a = ev.get("args") or {}
        if name in ("process_name", "thread_name") and "name" in a:
            model.meta_names[(str(ev.get("pid")), str(ev.get("tid")), name)] = a["name"]
        return cat
    if cat == CAT_FLOW:
        model.flows.append((_int(ev.get("id"), -1), cat, float(ev.get("ts") or 0.0),
                            str(ev.get("bp") or "")))
        return cat

    if not isinstance(ev.get("tid"), (int, float)) or not isinstance(ev.get("pid"), (int, float)):
        return CAT_OTHER
    ts = float(ev.get("ts") or 0.0)
    dur = float(ev.get("dur") or 0.0)
    tid = _int(ev.get("tid"), 0)
    pid = _int(ev.get("pid"), 0)
    nid = model.names.intern(name)
    a = ev.get("args") or {}
    idx = _int(a.get("Ev Idx"), -1)

    if cat == CAT_PY:
        model.py.append(ts, dur, tid, pid, nid,
                        _int(a.get("Python id"), -1), _int(a.get("Python parent id"), -1), idx)
    elif cat in (CAT_OP, CAT_UA):
        model.op.append(ts, dur, tid, pid, nid,
                        _int(a.get("External id"), -1), _int(a.get("Record function id"), -1),
                        _int(a.get("Sequence number"), -1), _int(a.get("Fwd thread id"), -1),
                        cat, idx)
    elif cat in (CAT_RT, CAT_DRV):
        model.rt.append(ts, dur, tid, pid, nid,
                        _int(a.get("External id"), -1), _int(a.get("correlation"), -1),
                        1 if cat == CAT_DRV else 0, idx)
    elif cat in (CAT_KN, CAT_MEM):
        g = a.get("grid") or []
        b = a.get("block") or []
        gp = (_int(g[0]) * _int(g[1]) * _int(g[2])
              if isinstance(g, (list, tuple)) and len(g) == 3 else -1)
        bp = (_int(b[0]) * _int(b[1]) * _int(b[2])
              if isinstance(b, (list, tuple)) and len(b) == 3 else -1)
        model.kn.append(ts, dur, tid, pid, nid,
                        _int(a.get("External id"), -1), _int(a.get("correlation"), -1),
                        _int(a.get("stream"), tid), _int(a.get("device"), 0),
                        float(a.get("queued") or 0.0), gp, bp,
                        _int(a.get("registers per thread"), -1),
                        float(a.get("est. achieved occupancy %") or -1.0),
                        1 if cat == CAT_MEM else 0, idx)
    return cat
