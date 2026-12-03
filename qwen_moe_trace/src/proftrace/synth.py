"""合成 trace 生成器：规模可控、真值可查、可注入病态。

用途
----
1. benchmark：造 400MB / 3.5GB 级 trace，量 naive 与 fast 的差距；
2. 验收 L1：注入 10 个"盲"热点（某个 Python 帧的 kernel 慢 100 倍），
   检验工具能否把它排到第一 —— 生成器写出的真值文件工具**不读**；
3. 单元测试：小规模 + 已知答案。

真值设计
--------
每个 GPU kernel 的名字里编码了它所属的 Python 叶子帧（`kernel_<leaf>`），
真值文件额外给出完整调用链。反向 op 与前向 op 同名，按逆序 LIFO 配对，
因此反向 kernel 的期望链 = 对应前向叶子的链。

结构约定（与真实 kineto trace 对齐）
-----------------------------------
* Python 帧按 ``<module> > train_step > L{layer} > fwd_leaf_{layer}_{leaf}``
  逐层嵌套，``Python parent id`` / ``Python id`` 全部正确；
* 每个 step 一条 ``ProfilerStep#N`` user_annotation，**在整个 step 事件都写完之后**
  才落盘，且覆盖前向 + 反向全程（与 kineto 的写法一致）；
* 反向 op 跑在另一个线程（tid=200）上，该线程没有 python_function 事件，
  因此工具只能靠结构 + 名字反查把它挂回前向叶子；
* 反向按**算子**逆序发射（不是按叶子帧逆序）：真实 autograd 以图节点（单个 op）
  为单位逆序执行，同帧多 op 时只有算子级逆序才能让 LIFO 逐条配对正确。

验证方法与实测数字见 ``docs/VERIFICATION.md``（§3 盲热点门、§4 单测、§5 性能基准）。
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

_HEAD = ('{"schemaVersion": 1, "deviceProperties": [{"name": "NVIDIA H100 PCIe", "id": 0}], '
         '"traceEvents": [')


def _ev_py(name, tid, ts, dur, py_id, parent, idx, buf):
    buf.append(f'{{"ph":"X","cat":"python_function","name":"{name}","pid":0,"tid":{tid},'
               f'"ts":{ts:.3f},"dur":{dur:.3f},"args":{{"Python id":{py_id},'
               f'"Python parent id":{parent},"Ev Idx":{idx}}}}}')


def _ev_op(name, tid, ts, dur, ext, seq, fwd_tid, cat, idx, buf):
    buf.append(f'{{"ph":"X","cat":"{cat}","name":"{name}","pid":0,"tid":{tid},'
               f'"ts":{ts:.3f},"dur":{dur:.3f},"args":{{"External id":{ext},'
               f'"Record function id":{ext},"Sequence number":{seq},"Fwd thread id":{fwd_tid},'
               f'"Ev Idx":{idx}}}}}')


def _ev_rt(name, tid, ts, dur, ext, corr, idx, buf):
    a = f'"External id":{ext},"correlation":{corr},"Ev Idx":{idx}'
    buf.append(f'{{"ph":"X","cat":"cuda_runtime","name":"{name}","pid":0,"tid":{tid},'
               f'"ts":{ts:.3f},"dur":{dur:.3f},"args":{{{a}}}}}')


def _ev_kn(name, stream, ts, dur, corr, idx, grid=1024, block=128, occ=42.5, buf=None, ext=0):
    buf.append(f'{{"ph":"X","cat":"kernel","name":"{name}","pid":0,"tid":{stream},'
               f'"ts":{ts:.3f},"dur":{dur:.3f},"args":{{"External id":{ext},'
               f'"correlation":{corr},"stream":{stream},"device":0,"queued":{ts:.3f},'
               f'"grid":[{grid},1,1],"block":[{block},1,1],'
               f'"registers per thread":64,"est. achieved occupancy %":{occ},"Ev Idx":{idx}}}}}')


def synth_trace(out, *, steps: int = 10, py_per_step: int = 50, ops_per_py: int = 1,
                kernels_per_op: int = 2, autograd: bool = True,
                drop_correlation: float = 0.0, drop_external_id: float = 0.0,
                hot_leaf: Optional[int] = None, hot_factor: float = 100.0,
                target_events: Optional[int] = None, truth_path=None,
                seed: int = 0) -> Dict:
    rng = random.Random(seed)
    if target_events:
        per_leaf = 4 + ops_per_py * (1 + 1 + kernels_per_op) + (3 if autograd else 0)
        steps = max(1, steps)
        py_per_step = max(1, int(target_events / steps / max(1, per_leaf)))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    truth: Dict[str, List[str]] = {}
    n_events = 0
    idx = 0
    py_id = 1
    clock = 1000.0
    t0 = time.time()
    f = open(out, "w", encoding="utf-8")
    f.write(_HEAD)
    buf: List[str] = []
    first = True

    def flush() -> None:
        nonlocal buf, first
        if not buf:
            return
        f.write(("" if first else ",") + ",".join(buf))
        first = False
        buf = []

    try:
        for step in range(steps):
            step_hot = hot_leaf if hot_leaf is not None else -1
            step_start = clock
            per_layer = max(1, py_per_step // 4 or 1)
            n_layers = (py_per_step + per_layer - 1) // per_layer
            # 先给本 step 的 Python 帧分配 id，再统一写出，保证父链是
            #   <module> > train_step > L{layer} > leaf
            module_id = py_id
            ts_id = py_id + 1
            layer_base = py_id + 2
            leaf_base = layer_base + n_layers
            py_id = leaf_base + py_per_step
            # 前向：每个叶子帧一条 op + launch + kernel
            leaf_spans = []      # (leaf_name, layer, ts, dur)
            fwd_ops = []         # (leaf_name, layer, op_idx)，按发射顺序
            for leaf in range(py_per_step):
                layer = min(n_layers - 1, leaf // per_layer)
                leaf_name = f"fwd_leaf_{layer}_{leaf}"
                base = clock
                # op 内部：ops_per_py 个 launch + kernel
                for o in range(ops_per_py):
                    ext = idx
                    corr = idx
                    rt_ts = clock
                    op_start = clock
                    rt_dur = 1.0
                    clock += rt_dur
                    kd = 4.0
                    if step_hot >= 0 and leaf == step_hot:
                        kd = 4.0 * hot_factor
                    for k in range(kernels_per_op):
                        kn_name = (f"kernel_{leaf_name}_{k}" if kernels_per_op > 1
                                   else f"kernel_{leaf_name}")
                        idx += 1
                        _ev_kn(kn_name, 7, clock, kd, corr, idx, buf=buf, ext=ext)
                        truth.setdefault(kn_name, ["<module>", "train_step", f"L{layer}", leaf_name])
                        n_events += 1
                        clock += kd
                    idx += 1
                    _ev_rt("cudaLaunchKernel", 100, rt_ts, rt_dur, ext, corr, idx, buf)
                    n_events += 1
                    idx += 1
                    _ev_op("aten::mm", 100, op_start, clock - op_start + 0.2, ext,
                           idx, -1, "cpu_op", idx, buf)
                    n_events += 1
                    fwd_ops.append((leaf_name, layer, o))
                o_end = clock
                leaf_spans.append((leaf_name, layer, base - 0.2, o_end - base + 0.4))
                clock += 0.3
            # Python 链：叶子帧 -> 层帧 -> train_step -> <module>（父 id 全部正确）
            for k, (leaf_name, layer, ts, dur) in enumerate(leaf_spans):
                idx += 1
                _ev_py(leaf_name, 100, ts, dur, leaf_base + k, layer_base + layer, idx, buf)
                n_events += 1
            for ly in range(n_layers):
                sp = [s for s in leaf_spans if s[1] == ly]
                idx += 1
                _ev_py(f"L{ly}", 100, sp[0][2] - 0.2,
                       (sp[-1][2] + sp[-1][3]) - (sp[0][2] - 0.2) + 0.2,
                       layer_base + ly, ts_id, idx, buf)
                n_events += 1
            # 反向：autograd 线程，算子名与前向相同 -> 按**算子**逆序执行，LIFO 逐条配对。
            # 真实 autograd 就是以图节点（= 单个 op）为单位逆序执行的，所以这里必须
            # 按 op 逆序发射，而不是按叶子帧逆序：一个叶子有多个同名 op 时，按帧逆序
            # 会让 LIFO 配错（第 k 条反向 op 拿到隔壁叶子的前向 op）。
            if autograd:
                for leaf_name, layer, o in reversed(fwd_ops):
                    ext = 10 ** 7 + idx
                    corr = ext
                    idx += 1
                    _ev_op("aten::mm", 200, clock, 3.0, ext, o, 100, "cpu_op", idx, buf)
                    n_events += 1
                    idx += 1
                    _ev_rt("cudaLaunchKernel", 200, clock, 0.8, ext, corr, idx, buf)
                    n_events += 1
                    kn_name = f"kernel_{leaf_name}_b{o}"
                    idx += 1
                    _ev_kn(kn_name, 7, clock + 0.9, 3.0, corr, idx, buf=buf, ext=ext)
                    truth[kn_name] = ["<module>", "train_step", f"L{layer}", leaf_name]
                    n_events += 1
                    clock += 3.0
            # 本 step 的 ProfilerStep 注释：覆盖前向 + 反向（与 kineto 一致，最后写）
            idx += 1
            _ev_op(f"ProfilerStep#{step}", 100, step_start - 1.0, clock - step_start + 1.5,
                   -1, -1, -1, "user_annotation", idx, buf)
            n_events += 1
            idx += 1
            _ev_py("train_step", 100, step_start - 0.6, clock - step_start + 1.0, ts_id, module_id, idx, buf)
            idx += 1
            _ev_py("<module>", 100, step_start - 0.8, clock - step_start + 1.4, module_id, 0, idx, buf)
            n_events += 2
            clock += 2.0                    # step 间留缝，ProfilerStep 窗口不重叠
            flush()
            if step % max(1, steps // 10) == 0:
                print(f"[synth] step {step + 1}/{steps} events={n_events:,} "
                      f"{out.stat().st_size / 2**20:.0f}MB", flush=True)
        f.write("]}")
    finally:
        f.close()
    meta = {"events": n_events, "bytes": out.stat().st_size, "steps": steps,
            "py_per_step": py_per_step, "kernels": len(truth),
            "gen_s": round(time.time() - t0, 2)}
    print(f"[synth] {out} {meta}", flush=True)
    if truth_path:
        Path(truth_path).write_text(json.dumps(
            {"kernels": truth, "params": meta, "hot_leaf": hot_leaf}, indent=0))
    return meta
