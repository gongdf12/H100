"""proftrace 的回归测试：链推断、ProfilerStep 去重、L1 验收门。

全部基于合成 trace（``proftrace.synth``），不依赖 GPU / 真实 trace 文件，
单文件跑完 < 10s：``pytest tests -q``。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from proftrace import load_model
from proftrace.chain import (P_AUTOGRAD_LIFO, P_PYTHON_STACK, Chains)
from proftrace.cli import _l1_blind_hotspot_gate, main
from proftrace.diag import Diagnostics
from proftrace.index import TraceIndex
from proftrace.stackcache import PyStackIndex, naive_resolve_many
from proftrace.synth import synth_trace

STEPS = 3
LEAVES = 8
OPS = 2                     # 每个叶子帧里的同名 op 数（用于验证 LIFO 的粒度）


@pytest.fixture(scope="module")
def synth(tmp_path_factory) -> dict:
    """一份小合成 trace + 真值（前向 + 反向 + 正确父链）。"""
    d = tmp_path_factory.mktemp("synth")
    trace = d / "t.json"
    truth = d / "t.truth.json"
    meta = synth_trace(trace, steps=STEPS, py_per_step=LEAVES, ops_per_py=OPS,
                       kernels_per_op=2, hot_leaf=None, truth_path=truth, seed=1)
    return {"dir": d, "trace": trace, "truth": json.loads(truth.read_text()),
            "meta": meta, "model": load_model(trace)}


# --------------------------------------------------------------- 链推断正确性
def test_synth_gt_parent_chain(synth):
    """所有 kernel 推断出的栈必须与合成时写入的真值逐字一致。"""
    chains = Chains(synth["model"], algo="fast")
    names = synth["model"].names
    kn = synth["model"].kn
    want = synth["truth"]["kernels"]
    seen = set()
    for i in range(kn.n):
        nm = names[kn["name"][i]]
        if nm not in want:
            continue
        stack = chains.kernel_stack(i)
        assert list(stack) == want[nm], f"{nm}: {list(stack)} != {want[nm]}"
        seen.add(nm)
    assert seen == set(want), f"未覆盖到的真值 kernel: {set(want) - seen}"


def test_backward_ops_have_autograd_attribution(synth):
    """反向 kernel 必须经由 autograd 路径归属，且不得与同线程前向栈混淆。"""
    chains = Chains(synth["model"], algo="fast")
    py = chains.model.py
    names = synth["model"].names
    py_names = {names[py["name"][i]] for i in range(py.n)}
    assert "train_step" in py_names                     # 合成器确实产出了正确父链
    kn = synth["model"].kn
    n_bwd = sum(1 for i in range(kn.n) if "_b" in names[kn["name"][i]])
    assert n_bwd == STEPS * LEAVES * OPS
    meth = [chains.op_pym[chains.kn_op[i]] for i in range(kn.n)]
    lifo = sum(1 for v in meth if v == P_AUTOGRAD_LIFO)
    assert lifo == n_bwd, f"反向 kernel 只有 {lifo} 条走了 LIFO（应 {n_bwd}）"
    # 反向 op 全部落 autograd 线程（tid=200），不应有任何一个被当成前向 op
    op = chains.model.op
    for i in range(op.n):
        if op["tid"][i] == 200:
            assert chains.op_pym[i] != P_PYTHON_STACK


# --------------------------------------------------------- 顶层 meta 解析
def test_trace_meta_parsed(synth):
    """顶层元信息（deviceProperties 等）必须能解析出来。

    真实 kineto 文件的前缀停在 ``"baseTimeNanoseconds": <数字>,`` 这种
    「完整 key:value + 逗号」处；早期实现只试 ``null}``，导致 meta 恒为空，
    ``convert`` 写出的富化 trace 会丢掉 deviceProperties。
    """
    meta = synth["model"].meta
    assert meta, "meta 为空：前缀补全逻辑没有命中真实文件形态"
    assert meta["schemaVersion"] == 1
    assert meta["deviceProperties"][0]["name"] == "NVIDIA H100 PCIe"
    assert "traceEvents" not in meta


# ------------------------------------------------- ProfilerStep 去重 / step_of
def _add_dual_profiler_steps(src: Path, dst: Path) -> None:
    """模拟 kineto 的重复 ProfilerStep：同一名字再多两条事件。

    * 伪线程上的 ~2us 影子事件（ts 在主事件内部）
    * 主线程上一条**更短**的副本（不能被误当成真窗口）
    """
    doc = json.loads(src.read_text())
    ev = doc["traceEvents"]
    extra = []
    for e in list(ev):
        if not str(e.get("name", "")).startswith("ProfilerStep"):
            continue
        extra.append({"ph": "X", "cat": "user_annotation", "name": e["name"],
                      "pid": 1, "tid": 999001, "ts": e["ts"] + 1.0, "dur": 2.0,
                      "args": {}})
        extra.append({"ph": "X", "cat": "user_annotation", "name": e["name"],
                      "pid": e["pid"], "tid": e["tid"],
                      "ts": e["ts"] + 2.0, "dur": max(1.0, e["dur"] * 0.5),
                      "args": {}})
    doc["traceEvents"] = ev + extra
    dst.write_text(json.dumps(doc))


def test_dual_profiler_step_deduped(synth, tmp_path):
    """重复 ProfilerStep 事件不能污染 step_of（旧实现会被 2us 影子事件打偏）。"""
    dup = tmp_path / "dup.json"
    _add_dual_profiler_steps(synth["trace"], dup)
    model = load_model(dup)
    index = TraceIndex(model)

    assert len(index.steps) == STEPS, f"step 数应去重成 {STEPS}，实际 {len(index.steps)}"
    assert len({index.step_name(k) for k in range(len(index.steps))}) == STEPS

    # 每个 step 窗口内的任意时刻都应命中自己，且 mid/尾部都不能被判成 -1
    for k, (s, e, _op) in enumerate(index.steps_table()):
        for ts in (s + 0.5, (s + e) / 2, e - 0.5):
            assert index.step_of(ts) == k
    assert index.step_of(index.steps_table()[0][0] - 10.0) == -1
    assert index.step_of(index.steps_table()[-1][1] + 10.0) == -1


def test_step_of_is_monotonic_across_ops(synth):
    """对所有 op 按时间扫描：step_of 只在 step 边界处 +1，绝不能来回跳。"""
    model = synth["model"]
    index = TraceIndex(model)
    op = model.op
    order = sorted(range(op.n), key=lambda i: op["ts"][i])
    last = -1
    for i in order:
        k = index.step_of(op["ts"][i])
        if k < 0:
            continue
        assert k >= last, f"step_of 回退：{last} -> {k} @ts={op['ts'][i]}"
        last = k
    assert last == len(index.steps) - 1


def test_backward_step_matches_forward_step(synth):
    """反向 op 与其 LIFO 配对到的前向 op 必须同属一个 ProfilerStep。"""
    chains = Chains(synth["model"], algo="fast")
    op, py, index = synth["model"].op, synth["model"].py, chains.index
    checked = 0
    for i in range(op.n):
        if chains.op_pym[i] != P_AUTOGRAD_LIFO or chains.op_py[i] < 0:
            continue
        p = chains.op_py[i]
        assert index.step_of(op["ts"][i]) == index.step_of(py["ts"][p])
        checked += 1
    assert checked == STEPS * LEAVES * OPS


# ------------------------------------------------------------ fast vs naive
def test_fast_resolver_matches_naive(synth):
    """扫描线实现必须与朴素实现逐条一致（含边界时刻）。"""
    model = synth["model"]
    op = model.op
    keys = [(op["pid"][i], op["tid"][i]) for i in range(op.n)]
    tss = [op["ts"][i] for i in range(op.n)]
    fast = PyStackIndex(model).resolve_many(keys, tss)
    naive = naive_resolve_many(model, keys, tss)
    assert fast == naive
    assert any(v >= 0 for v in fast)


# -------------------------------------------------------------- L1 验收门
def test_l1_blind_hotspot_gate_pass():
    """L1.4：合成 trace 注入 ×100 慢帧，工具必须盲排 Top1 且占比 ≥ 30%。"""
    gates = _l1_blind_hotspot_gate(SimpleNamespace(), steps=4, py_per_step=40)
    assert len(gates) == 1
    g = gates[0]
    assert g["pass"], g["detail"]
    assert "L1.4" in g["name"]


def test_validate_all_pass_on_synth(synth):
    """端到端：`proftrace validate` 在合成 trace 上必须全绿（含 L1.4）。"""
    rc = main(["validate", "--input", str(synth["trace"])])
    assert rc == 0


def test_validate_skip_blind(synth):
    """--skip-blind 只跳过 L1.4，其它门照常判定。"""
    rc = main(["validate", "--input", str(synth["trace"]), "--skip-blind"])
    assert rc == 0


def test_top_frames_self_us_ranking(synth):
    """self_us 排序取到的是叶子帧（独占时间），min_depth 生效。"""
    model = synth["model"]
    diag = Diagnostics(model, Chains(model, algo="fast"))
    rows = diag.top_frames(n=5, by="self_us", min_depth=2)
    assert rows and all(len(r["stack"]) >= 2 for r in rows)
    assert rows[0]["self_us"] <= rows[0]["gpu_us"] + 1e-6
    assert rows == sorted(rows, key=lambda r: -r["self_us"])
