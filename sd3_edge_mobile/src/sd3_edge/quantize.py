"""INT4 / W4A16 权重量化（ORT `MatMulNBits` / `GatherBlockQuantized`）。

要点（都在代码里被断言/打印，不靠记忆）：
  * 只有 `MatMul` / `Gather` 会被量化 → 先把 `Gemm` 改写成 `MatMul+Add`（见 export_onnx.gemm_to_matmul）。
  * `block_size` 必须是 >=16 的 2 的幂，且 MatMul 的 K 维（权重 axis 0）要能整除它。
  * `accuracy_level=4` 表示 MatMulNBits 内部用 int8 做 GEMM 累加（W4A16 里精度最好的档）。
  * `nodes_to_exclude` 匹配的是 **ONNX 节点名**（不是模块名），这里用子串匹配自动生成。
  * NNAPI / QNN **不支持** MatMulNBits → Android 端必须锁 CPU EP（见 android/README.md）。
"""
from __future__ import annotations

import inspect
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .utils import LOG, file_size, human_size


def _quantizer_module():
    """ORT 1.20 叫 matmul_4bits_quantizer，1.2x 之后叫 matmul_nbits_quantizer。"""
    try:
        from onnxruntime.quantization import matmul_nbits_quantizer as mod  # ORT >= 1.21
        return mod
    except ImportError:
        from onnxruntime.quantization import matmul_4bits_quantizer as mod  # ORT 1.20.x
        return mod


def _filter_kwargs(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """按构造函数签名裁剪参数，兼容不同 ORT 版本。"""
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return kwargs
    allowed = {k: v for k, v in kwargs.items() if k in params}
    dropped = sorted(set(kwargs) - set(allowed))
    if dropped:
        LOG.warning("%s 不支持参数 %s，已忽略", cls.__name__, dropped)
    return allowed


def build_algo_config(
    algo: str,
    block_size: int = 64,
    is_symmetric: bool = True,
    accuracy_level: int = 4,
    quantize_gather: bool = True,
):
    mod = _quantizer_module()
    op_types: Tuple[str, ...] = ("MatMul", "Gather") if quantize_gather else ("MatMul",)
    quant_axes: Tuple[Tuple[str, int], ...] = (
        (("MatMul", 0), ("Gather", 1)) if quantize_gather else (("MatMul", 0),)
    )
    common = dict(
        quant_format=mod.QuantFormat.QOperator,
        op_types_to_quantize=op_types,
        quant_axes=quant_axes,
    )

    algo = algo.lower()
    if algo in ("default", "rtn"):
        cls = getattr(mod, "DefaultWeightOnlyQuantConfig")
        return cls(
            **_filter_kwargs(
                cls,
                dict(
                    block_size=block_size,
                    is_symmetric=is_symmetric,
                    accuracy_level=accuracy_level,
                    bits=4,
                    **common,
                ),
            )
        )

    if algo == "hqq":
        cls = getattr(mod, "HQQWeightOnlyQuantConfig")
        return cls(**_filter_kwargs(cls, dict(block_size=block_size, bits=4, axis=1, **common)))

    if algo in ("gptq", "awq", "nvawq"):
        raise NotImplementedError(
            f"algo={algo} 需要逐节点的校准数据（CalibrationDataReader 以 MatMul 节点名为 key），"
            "ORT 官方建议走 GenAI model builder / Olive 流程，本工具链不内置；"
            "请用 --algo default（RTN blockwise, block_size=64, symmetric）或 --algo hqq。"
        )

    raise ValueError(f"未知 algo: {algo}（可选 default / rtn / hqq）")


def resolve_exclude_nodes(model, substrings: Sequence[str]) -> List[str]:
    """把模块名子串映射成 ONNX 节点名；同时打印命中情况便于核对。"""
    hits: Dict[str, List[str]] = {s: [] for s in substrings if s}
    for node in model.graph.node:
        if node.op_type not in ("MatMul", "Gather"):
            continue
        for sub in hits:
            if sub in node.name:
                hits[sub].append(node.name)
    names: List[str] = sorted({n for v in hits.values() for n in v})
    for sub, found in hits.items():
        LOG.info("exclude[%s] -> %d nodes%s", sub, len(found), "" if found else "  (⚠ 未命中任何节点)")
    return names


def check_block_alignment(model, block_size: int, op_types: Iterable[str] = ("MatMul",)) -> Dict[str, Any]:
    """体检：哪些待量化的 MatMul 的 K 维无法被 block_size 整除（会被 ORT 拒绝或走慢路径）。"""
    from onnx import numpy_helper

    inits = {i.name: i for i in model.graph.initializer}
    op_types = set(op_types)
    bad: List[Dict[str, Any]] = []
    total = 0
    for node in model.graph.node:
        if node.op_type not in op_types or len(node.input) < 2 or node.input[1] not in inits:
            continue
        total += 1
        if node.op_type != "MatMul":
            continue
        arr = numpy_helper.to_array(inits[node.input[1]])
        k = int(arr.shape[0])
        if k % block_size != 0:
            bad.append({"node": node.name, "weight_shape": list(arr.shape), "k": k})
    report = {"checked": total, "misaligned": bad, "block_size": block_size}
    if bad:
        LOG.warning(
            "%d/%d 个 MatMul 的 K 维不能整除 block_size=%d，例如 %s",
            len(bad),
            total,
            block_size,
            bad[:3],
        )
    else:
        LOG.info("all %d MatMul weights are aligned to block_size=%d", total, block_size)
    return report


def quantize_int4(
    src_path: str | Path,
    dst_path: str | Path,
    block_size: int = 64,
    is_symmetric: bool = True,
    accuracy_level: int = 4,
    algo: str = "default",
    quantize_gather: bool = True,
    exclude_substrings: Sequence[str] = (),
    nodes_to_exclude: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """执行 INT4 权重量化，返回报告。"""
    import onnx

    src_path, dst_path = Path(src_path), Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    mod = _quantizer_module()

    LOG.info("loading %s (%s) for 4bit quant ...", src_path.name, human_size(file_size(src_path)))
    model = onnx.load(str(src_path), load_external_data=True)

    # 旧产物必须先删：onnx.save_model 以追加模式写 .data，重复量化会让体积翻倍
    for suffix in ("", ".data", ".onnx_data"):
        stale = Path(str(dst_path) + suffix)
        if stale.is_file():
            stale.unlink()

    excluded = list(nodes_to_exclude or [])
    if exclude_substrings:
        excluded += resolve_exclude_nodes(model, list(exclude_substrings))
        excluded = sorted(set(excluded))

    alignment = check_block_alignment(model, block_size)

    algo_cfg = build_algo_config(
        algo,
        block_size=block_size,
        is_symmetric=is_symmetric,
        accuracy_level=accuracy_level,
        quantize_gather=quantize_gather,
    )
    op_types = tuple(algo_cfg.op_types_to_quantize or ("MatMul",))
    quant_axes = tuple(algo_cfg.quant_axes or (("MatMul", 0),))

    quantizer = mod.MatMulNBitsQuantizer(
        model,
        bits=4,
        block_size=block_size,
        is_symmetric=is_symmetric,
        accuracy_level=accuracy_level,
        nodes_to_exclude=excluded,
        quant_format=mod.QuantFormat.QOperator,
        op_types_to_quantize=op_types,
        quant_axes=quant_axes,
        algo_config=algo_cfg,
    )
    quantizer.process()
    quantizer.model.save_model_to_file(str(dst_path), use_external_data_format=True)

    src_bytes = file_size(src_path)
    dst_bytes = file_size(dst_path)
    report = {
        "src": str(src_path),
        "dst": str(dst_path),
        "src_bytes": src_bytes,
        "src_human": human_size(src_bytes),
        "dst_bytes": dst_bytes,
        "dst_human": human_size(dst_bytes),
        "compression": round(src_bytes / max(dst_bytes, 1), 3),
        "bits": 4,
        "block_size": block_size,
        "is_symmetric": is_symmetric,
        "accuracy_level": accuracy_level,
        "algo": algo,
        "op_types": list(op_types),
        "quant_axes": [list(x) for x in quant_axes],
        "excluded_nodes": excluded,
        "alignment": alignment,
    }
    LOG.info(
        "int4 done: %s -> %s (%s, x%.2f)",
        report["src_human"],
        report["dst_human"],
        dst_path.name,
        report["compression"],
    )
    return report


def quantize_int8_dynamic(
    src_path: str | Path,
    dst_path: str | Path,
    per_channel: bool = True,
    op_types: Sequence[str] = ("MatMul", "Conv"),
    exclude_substrings: Sequence[str] = ("post_quant_conv",),
) -> Dict[str, Any]:
    """VAE 的备选方案：int8 动态量化。"""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src_path, dst_path = Path(src_path), Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", ".data", ".onnx_data"):
        stale = Path(str(dst_path) + suffix)
        if stale.is_file():
            stale.unlink()

    nodes_to_exclude: List[str] = []
    if exclude_substrings:
        import onnx

        model = onnx.load(str(src_path), load_external_data=False)
        for node in model.graph.node:
            if any(s in node.name for s in exclude_substrings):
                nodes_to_exclude.append(node.name)

    quantize_dynamic(
        model_input=str(src_path),
        model_output=str(dst_path),
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        op_types_to_quantize=list(op_types),
        nodes_to_exclude=nodes_to_exclude,
        use_external_data_format=file_size(src_path) > (1 << 30),
    )
    src_bytes, dst_bytes = file_size(src_path), file_size(dst_path)
    return {
        "src": str(src_path),
        "dst": str(dst_path),
        "dst_bytes": dst_bytes,
        "dst_human": human_size(dst_bytes),
        "compression": round(src_bytes / max(dst_bytes, 1), 3),
        "weight_type": "QInt8",
        "per_channel": per_channel,
        "op_types": list(op_types),
        "excluded_nodes": nodes_to_exclude,
    }


def group_nodes_by_scope(model) -> Dict[str, int]:
    """按 transformer block 前缀统计 MatMul / MatMulNBits 数，用于报告逐层覆盖情况。"""
    groups: Dict[str, int] = {}
    for node in model.graph.node:
        if node.op_type not in ("MatMul", "MatMulNBits"):
            continue
        m = re.match(r"^(/transformer_blocks\.\d+)/", node.name)
        if m:
            key = m.group(1)
        elif "/" in node.name:
            key = node.name.split("/")[0]
        else:
            key = "root"
        groups[key] = groups.get(key, 0) + 1
    return groups

