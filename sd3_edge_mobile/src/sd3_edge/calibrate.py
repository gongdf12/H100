"""确定性验证输入 + 数值比对指标 + 逐 block 灵敏度分析。

本工具链默认 **不需要校准数据**（W4A16 的 RTN/HQQ 都是 data-free）。
这里提供的是另一件事：
  1. 可复现的固定输入（同一 seed → 同一 batch），让 fp32 / int4 / torch 三条路径吃同样的数据；
  2. 评测指标（PSNR / rel-L2 / cosine）；
  3. 逐 block 灵敏度：把每个 transformer block 的输出临时挂成 ONNX graph output，
     跑一次 fp32 与一次 int4，比较各 block 输出的相对误差 —— 一次前向就能给出
     "哪几层最怕 4bit" 的排序，用于生成 keep-fp16 名单。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .utils import LOG

# --------------------------------------------------------------------------------------
# 确定性输入
# --------------------------------------------------------------------------------------


def make_noise_latents(
    seed: int,
    batch: int = 1,
    channels: int = 16,
    height: int = 64,
    width: int = 64,
    dtype: str = "float32",
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((batch, channels, height, width)).astype(dtype)


def make_text_embeds(
    seed: int, batch: int = 1, seq_len: int = 154, joint_dim: int = 4096, dtype: str = "float32"
) -> np.ndarray:
    rng = np.random.default_rng(seed + 1)
    return (rng.standard_normal((batch, seq_len, joint_dim)) * 0.5).astype(dtype)


def make_pooled(seed: int, batch: int = 1, dim: int = 2048, dtype: str = "float32") -> np.ndarray:
    rng = np.random.default_rng(seed + 2)
    return rng.standard_normal((batch, dim)).astype(dtype)


def make_timestep(value: float = 999.0, batch: int = 1, dtype: str = "float32") -> np.ndarray:
    return np.full((batch,), value, dtype=dtype)


def make_transformer_feeds(
    seed: int = 1234,
    batch: int = 1,
    latent_channels: int = 16,
    latent_hw: int = 64,
    seq_len: int = 154,
    joint_dim: int = 4096,
    pooled_dim: int = 2048,
    dtype: str = "float32",
) -> Dict[str, np.ndarray]:
    """与 ONNX 输入名一一对应（顺序无关，ORT 按名字喂）。"""
    return {
        "hidden_states": make_noise_latents(seed, batch, latent_channels, latent_hw, latent_hw, dtype),
        "encoder_hidden_states": make_text_embeds(seed, batch, seq_len, joint_dim, dtype),
        "pooled_projections": make_pooled(seed, batch, pooled_dim, dtype),
        "timestep": make_timestep(999.0, batch, dtype),
    }


# --------------------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------------------


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = max(float(np.linalg.norm(a)), 1e-12)
    return float(np.linalg.norm(a - b) / denom)


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 1.0
    return float(np.dot(a, b) / (na * nb))


def psnr(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    """两张 [0,1] 图像的 PSNR(dB)。完全相同返回 inf。"""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10((data_range**2) / mse))


def compare_arrays(a: np.ndarray, b: np.ndarray, name: str = "") -> Dict[str, Any]:
    return {
        "name": name,
        "shape": list(np.shape(a)),
        "rel_l2": rel_l2(a, b),
        "max_abs": max_abs(a, b),
        "cosine": cosine(a, b),
        "mean_abs": float(np.mean(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)))),
    }


def format_metrics(m: Dict[str, Any]) -> str:
    return (
        f"{str(m.get('name', ''))[:52]:<52s} rel_l2={m['rel_l2']:.5f} "
        f"max_abs={m['max_abs']:.5f} cos={m['cosine']:.6f}"
    )


# --------------------------------------------------------------------------------------
# 逐 block 灵敏度（fp32 vs int4，各跑一次前向）
# --------------------------------------------------------------------------------------


def _block_scope(node_name: str, num_blocks: int) -> Optional[int]:
    for b in range(num_blocks):
        if f"/transformer_blocks.{b}/" in node_name:
            return b
    return None


def instrument_block_outputs(
    src_path: str | Path, dst_path: str | Path, num_blocks: int
) -> List[str]:
    """把每个 transformer block 的"出口张量"追加成 graph output，返回新增输出名。"""
    import onnx

    src_path, dst_path = Path(src_path), Path(dst_path)
    model = onnx.load(str(src_path), load_external_data=True)
    graph = model.graph

    produced: Dict[str, int] = {}
    order: List[str] = []
    for node in graph.node:
        b = _block_scope(node.name, num_blocks)
        if b is None:
            continue
        for out in node.output:
            if out:
                produced[out] = b
                order.append(out)

    consumers: Dict[str, set] = {}
    for node in graph.node:
        b = _block_scope(node.name, num_blocks)
        scope = -1 if b is None else b
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, set()).add(scope)

    existing = {o.name for o in graph.output}
    exits: List[str] = []
    for tensor in order:
        b = produced[tensor]
        if tensor in existing:
            continue
        if any(c != b for c in consumers.get(tensor, set())):
            if tensor not in exits:
                exits.append(tensor)

    for name in exits:
        graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(
        model,
        str(dst_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=dst_path.name + ".data",
        size_threshold=1024,
    )
    LOG.info("instrumented %d block outputs -> %s", len(exits), dst_path.name)
    return exits


def run_onnx(
    path: str | Path,
    feeds: Dict[str, np.ndarray],
    output_names: Optional[Sequence[str]] = None,
    intra_op_threads: int = 8,
) -> Tuple[Dict[str, np.ndarray], float]:
    """跑一次 CPU EP 前向，返回 {输出名: ndarray} 与耗时。"""
    import time

    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = intra_op_threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    names = [o.name for o in sess.get_outputs()]
    want = [n for n in (output_names or names) if n in names]
    t0 = time.perf_counter()
    outs = sess.run(want, {k: v for k, v in feeds.items() if k in {i.name for i in sess.get_inputs()}})
    dt = time.perf_counter() - t0
    return {n: o for n, o in zip(want, outs)}, dt


def block_sensitivity(
    fp32_path: str | Path,
    quant_path: str | Path,
    feeds: Dict[str, np.ndarray],
    num_blocks: int,
    tmp_dir: str | Path,
    intra_op_threads: int = 8,
) -> Dict[str, Any]:
    """比较 fp32 与 int4 在每个 block 出口的相对误差，输出排名与 keep-fp16 建议。"""
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    f32_inst = tmp_dir / "fp32_instrumented.onnx"
    q_inst = tmp_dir / "quant_instrumented.onnx"

    outs_f32_names = instrument_block_outputs(fp32_path, f32_inst, num_blocks)
    outs_q_names = instrument_block_outputs(quant_path, q_inst, num_blocks)
    common = [n for n in outs_f32_names if n in set(outs_q_names)]

    ref, t_ref = run_onnx(f32_inst, feeds, common, intra_op_threads)
    cand, t_q = run_onnx(q_inst, feeds, common, intra_op_threads)

    per_tensor: List[Dict[str, Any]] = []
    per_block: Dict[int, List[float]] = {}
    for name in common:
        m = compare_arrays(ref[name], cand[name], name)
        m["block"] = _block_scope(name, num_blocks)
        per_tensor.append(m)
        if m["block"] is not None:
            per_block.setdefault(m["block"], []).append(m["rel_l2"])

    ranked = sorted(
        (
            {"block": b, "mean_rel_l2": float(np.mean(v)), "max_rel_l2": float(np.max(v))}
            for b, v in per_block.items()
        ),
        key=lambda r: r["mean_rel_l2"],
        reverse=True,
    )
    errors = [r["mean_rel_l2"] for r in ranked] or [0.0]
    median = float(np.median(errors))

    for row in ranked:
        row["vs_median"] = round(row["mean_rel_l2"] / max(median, 1e-12), 2)

    LOG.info("── block sensitivity (int4 vs fp32), median rel_l2=%.5f", median)
    for row in ranked[:8]:
        LOG.info("   worst block %2d  rel_l2=%.5f (x%.2f of median)", row["block"], row["mean_rel_l2"], row["vs_median"])

    return {
        "reference_seconds": t_ref,
        "quant_seconds": t_q,
        "per_tensor": per_tensor,
        "per_block_ranked": ranked,
        "median_rel_l2": median,
    }


def recommend_keep_fp16(sensitivity: Dict[str, Any], factor: float = 1.5, top_k: int = 4) -> List[str]:
    """把误差显著高于中位数的 block 的模块名前缀，作为 --keep-fp16 输入。"""
    picks = [
        row["block"]
        for row in sensitivity.get("per_block_ranked", [])
        if row["mean_rel_l2"] > factor * max(sensitivity.get("median_rel_l2", 0.0), 1e-12)
    ][:top_k]
    return [f"transformer_blocks.{b}" for b in sorted(picks)]

