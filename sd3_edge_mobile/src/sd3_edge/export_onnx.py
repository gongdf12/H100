"""ONNX 导出封装（transformer / VAE decoder / CLIP / T5）+ 图改写 + 图体检。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .utils import LOG, ensure_dir, file_size, human_size


# --------------------------------------------------------------------------------------
# 导出用 wrapper：把 diffusers 的 dict/tuple 输出压平成纯张量
# --------------------------------------------------------------------------------------
class SD3TransformerWrapper(torch.nn.Module):
    """(hidden_states, encoder_hidden_states, pooled_projections, timestep) -> velocity"""

    def __init__(self, transformer: torch.nn.Module) -> None:
        super().__init__()
        self.transformer = transformer

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        pooled_projections: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        out = self.transformer(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            pooled_projections=pooled_projections,
            timestep=timestep,
            return_dict=False,
        )
        return out[0]


class VaeDecoderWrapper(torch.nn.Module):
    """latents(未反归一化) -> image[-1,1]。把 (x/scaling+shift) 烘进图里，端上直接喂 latents。

    ⚠ 顺序必须与 `AutoencoderKL._decode` 完全一致：
        z = latents / scaling_factor + shift_factor
        z = post_quant_conv(z)        ← 作用在 **latent** 上（16ch,64×64），不是图像！
        image = decoder(z)
      一开始把 post_quant_conv 放在 decoder 之后，结果亮度/对比度整体偏移（e2e PSNR 只有 13dB）。
    """

    def __init__(self, vae: torch.nn.Module) -> None:
        super().__init__()
        self.vae = vae
        self.scaling_factor = float(vae.config.scaling_factor)
        self.shift_factor = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        z = latents / self.scaling_factor + self.shift_factor
        post = getattr(self.vae, "post_quant_conv", None)
        if post is not None:
            z = post(z)
        return self.vae.decoder(z)


class ClipTextEncoderWrapper(torch.nn.Module):
    """input_ids -> (penultimate_hidden(B,77,C), text_embeds(B,C))。

    pipeline 里 `clip_skip=None` → `hidden_states[-2]`；`pooled = output[0]`。
    """

    def __init__(self, text_encoder: torch.nn.Module) -> None:
        super().__init__()
        self.text_encoder = text_encoder

    def forward(self, input_ids: torch.Tensor):
        out = self.text_encoder(input_ids=input_ids, output_hidden_states=True)
        return out.hidden_states[-2], out[0]


class T5EncoderWrapper(torch.nn.Module):
    def __init__(self, text_encoder: torch.nn.Module) -> None:
        super().__init__()
        self.text_encoder = text_encoder

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.text_encoder(input_ids=input_ids, attention_mask=None).last_hidden_state


# --------------------------------------------------------------------------------------
# 导出
# --------------------------------------------------------------------------------------
def export_onnx(
    module: torch.nn.Module,
    args: Sequence[torch.Tensor],
    output_path: str | Path,
    input_names: Sequence[str],
    output_names: Sequence[str],
    dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
    opset: int = 17,
    exporter: str = "ts",
) -> Path:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    # 清掉上一次的产物（含 .data）：onnx/torch 的外置权重写入都是追加模式，
    # 不清理的话同一个路径会越存越大。
    for suffix in ("", ".data", ".onnx_data"):
        stale = Path(str(output_path) + suffix)
        if stale.is_file():
            stale.unlink()
    before = {p.name for p in output_path.parent.iterdir() if p.is_file()}
    module.eval()

    kwargs: Dict[str, Any] = dict(
        input_names=list(input_names),
        output_names=list(output_names),
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
        external_data=True,
    )

    if exporter == "dynamo":
        try:
            dyn_kwargs = {k: v for k, v in kwargs.items() if k != "dynamic_axes"}
            dynamic_shapes = _dynamic_shapes_from_axes(dynamic_axes, input_names)
            if dynamic_shapes is not None:
                dyn_kwargs["dynamic_shapes"] = dynamic_shapes
            torch.onnx.export(module, tuple(args), str(output_path), dynamo=True, **dyn_kwargs)
            LOG.info("dynamo exporter ok -> %s (%s)", output_path.name, human_size(file_size(output_path)))
            consolidate_external_data(output_path)
            _cleanup_stray_export_files(output_path, before)
            return output_path
        except Exception as exc:  # noqa: BLE001
            LOG.warning("dynamo 导出失败(%s: %s)，回退 TorchScript exporter", type(exc).__name__, exc)
            exporter = "ts"

    if exporter != "ts":
        raise ValueError(f"未知 exporter: {exporter}")

    try:
        torch.onnx.export(module, tuple(args), str(output_path), dynamo=False, **kwargs)
    except TypeError as exc:
        LOG.warning("当前 torch 不接受 external_data 参数(%s)，重试", exc)
        kwargs.pop("external_data", None)
        torch.onnx.export(module, tuple(args), str(output_path), dynamo=False, **kwargs)

    consolidate_external_data(output_path)
    _cleanup_stray_export_files(output_path, before)
    LOG.info("ts exporter ok -> %s (%s)", output_path.name, human_size(file_size(output_path)))
    return output_path


def _dynamic_shapes_from_axes(
    dynamic_axes: Optional[Dict[str, Dict[int, str]]], input_names: Sequence[str]
) -> Optional[Dict[str, Dict[int, str]]]:
    """torch.export 风格：{input_name: {axis: 'name'}}，结构与 dynamic_axes 一致。"""
    if not dynamic_axes:
        return None
    picked = {name: dynamic_axes[name] for name in dynamic_axes if name in input_names}
    return picked or None


def set_env_for_export() -> None:
    """避免大模型导出时 protobuf 2GB 限制与线程抢占。"""
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")


# --------------------------------------------------------------------------------------
# 图改写：Gemm -> MatMul + Add
# --------------------------------------------------------------------------------------
def gemm_to_matmul(src_path: str | Path, dst_path: str | Path) -> int:
    """把 Gemm 改写成 MatMul+Add，返回改写个数。

    必要性：4bit  weight-only 量化只认 `MatMul` / `Gather`。`nn.Linear` 在输入是 2D 时会被导出成
    `Gemm`，不改写这些层会被静默跳过、保持 fp32/fp16（文本编码器里很常见）。
    """
    import onnx
    from onnx import helper, numpy_helper

    src_path, dst_path = Path(src_path), Path(dst_path)

    # 先用 load_external_data=False 做一次廉价探测：T5-XXL 这种 19GB 图不该为了
    # 一个"0 个 Gemm"的结论去全量加载。
    probe = onnx.load(str(src_path), load_external_data=False)
    if not any(n.op_type == "Gemm" for n in probe.graph.node):
        LOG.info("no Gemm node found in %s", src_path.name)
        del probe
        if src_path != dst_path:
            import shutil

            shutil.copy2(src_path, dst_path)
            for side in ("", ".data", ".onnx_data"):
                s = Path(str(src_path) + side)
                if side and s.is_file():
                    shutil.copy2(s, str(dst_path) + side)
        return 0
    del probe

    model = onnx.load(str(src_path), load_external_data=True)
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}

    new_nodes: List[Any] = []
    extra_inits: List[Any] = []
    converted = 0

    for node in graph.node:
        if node.op_type != "Gemm":
            new_nodes.append(node)
            continue

        attrs = {a.name: a for a in node.attribute}
        trans_a = int(attrs["transA"].i) if "transA" in attrs else 0
        trans_b = int(attrs["transB"].i) if "transB" in attrs else 0
        alpha = float(attrs["alpha"].f) if "alpha" in attrs else 1.0
        beta = float(attrs["beta"].f) if "beta" in attrs else 1.0

        if trans_a or len(node.input) < 3 or node.input[1] not in inits or node.input[2] not in inits:
            new_nodes.append(node)
            continue

        a_in, b_in, c_in = node.input[0], node.input[1], node.input[2]
        weight = numpy_helper.to_array(inits[b_in])
        if not trans_b and alpha == 1.0:
            # 最常见情况（transB=0/alpha=1）：直接复用原 initializer，省一份权重拷贝
            w_name = b_in
        else:
            if trans_b:
                weight = weight.T
            if alpha != 1.0:
                weight = weight * alpha
            w_name = f"{b_in}__matmul_weight"
            extra_inits.append(numpy_helper.from_array(np.ascontiguousarray(weight), w_name))

        bias_name = c_in
        if beta != 1.0:
            bias = numpy_helper.to_array(inits[c_in]) * beta
            bias_name = f"{c_in}__beta"
            extra_inits.append(numpy_helper.from_array(np.ascontiguousarray(bias), bias_name))

        mm_out = f"{node.output[0]}__mm"
        new_nodes.append(helper.make_node("MatMul", [a_in, w_name], [mm_out], name=f"{node.name}__matmul"))
        new_nodes.append(helper.make_node("Add", [mm_out, bias_name], [node.output[0]], name=f"{node.name}__add"))
        converted += 1

    if converted == 0:
        LOG.info("no Gemm node found in %s", src_path.name)
        if src_path != dst_path:
            onnx.save_model(model, str(dst_path))
        return 0

    del graph.node[:]
    graph.node.extend(new_nodes)
    graph.initializer.extend(extra_inits)

    # 清理不再被引用的旧 initializer（否则 transB 转换会让权重在文件里存两份）
    used = set()
    for node in graph.node:
        used.update(x for x in node.input if x)
    inputs = {i.name for i in graph.input}
    keep = [init for init in graph.initializer if init.name in used or init.name in inputs]
    dropped = len(graph.initializer) - len(keep)
    del graph.initializer[:]
    graph.initializer.extend(keep)
    if dropped:
        LOG.info("pruned %d unused initializers after Gemm rewrite", dropped)

    # 不做 onnx.shape_inference：模型 > 2GB 时 infer_shapes 需要把 proto 序列化到内存，
    # 会直接抛 "data ... exceeds the size limit"。ORT 加载时会自己再推理一遍形状。
    _save_with_external_data(model, dst_path)
    LOG.info("Gemm->MatMul: converted %d nodes -> %s", converted, dst_path.name)
    return converted


def _save_with_external_data(model: Any, dst_path: Path) -> None:
    """保存为"单个 .data 外置权重"的 ONNX。

    ⚠ 必须先删掉旧的 .data：onnx.save_model 是**追加**写入（open(mode="ab")），
      同一个路径重复保存会让权重越攒越多（实测 5.98GB 的文件被写成 24GB），
      ORT 虽然还能读（offset 从尾部算），但体积/校验/传输全部失控。
    """
    import onnx

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", ".data", ".onnx_data"):
        target = Path(str(dst_path) + suffix)
        if target.is_file():
            target.unlink()
    onnx.save_model(
        model,
        str(dst_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=dst_path.name + ".data",
        size_threshold=1024,
    )


def _cleanup_stray_export_files(onnx_path: Path, before: set) -> int:
    """torch 导出大模型时会把个别 Constant 的 value 也写成外置文件（形如 `_xxx_attr__value`）。"""
    keep = {onnx_path.name, onnx_path.name + ".data", onnx_path.name + ".onnx_data"}
    removable = {".json", ".png", ".txt", ".md", ".py"}
    removed = 0
    for p in onnx_path.parent.iterdir():
        if not p.is_file() or p.name in keep or p.name in before:
            continue
        if p.suffix in removable or p.suffix == ".onnx":
            continue
        p.unlink()
        removed += 1
    if removed:
        LOG.info("cleaned %d stray export files in %s", removed, onnx_path.parent)
    return removed


def _external_locations(onnx_path: Path) -> List[str]:
    """列出 proto 里引用到的外置权重文件名（不加载权重本体）。"""
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    locs = set()
    for init in model.graph.initializer:
        for entry in init.external_data:
            if entry.key == "location":
                locs.add(entry.value)
    return sorted(locs)


def consolidate_external_data(onnx_path: str | Path) -> Dict[str, Any]:
    """把 torch exporter 拆成一堆小文件的权重合并成 `<name>.data` 单文件。

    为什么必须做：
        `torch.onnx.export(external_data=True)` 默认 `all_tensors_to_one_file=False`，
        1.4B 参数的 transformer 会生成 **上千个** 无扩展名文件（每个 initializer 一个）。
        Android 侧 assets 打包、adb push、sha256 校验全都会变成灾难。
    """
    import onnx

    onnx_path = Path(onnx_path)
    before = _external_locations(onnx_path)
    if len(before) <= 1:
        return {"consolidated": False, "files_before": len(before)}

    target = onnx_path.name + ".data"
    model = onnx.load(str(onnx_path), load_external_data=True)
    # 先删掉旧的引用，避免 save_model 复用旧 location
    for init in model.graph.initializer:
        del init.external_data[:]
        init.data_location = onnx.TensorProto.DEFAULT
    _save_with_external_data(model, onnx_path)
    del model

    removed = 0
    for loc in before:
        if loc == target:
            continue
        p = onnx_path.parent / loc
        if p.is_file():
            p.unlink()
            removed += 1
    LOG.info(
        "consolidated external data: %d files -> %s (removed %d, %s)",
        len(before),
        target,
        removed,
        human_size(file_size(onnx_path)),
    )
    return {"consolidated": True, "files_before": len(before), "removed": removed, "location": target}


def simplify_if_possible(src_path: str | Path, dst_path: str | Path) -> bool:
    try:
        import onnx
        from onnxsim import simplify
    except ImportError:
        LOG.warning("onnxsim 未安装，跳过 simplify")
        return False
    try:
        model = onnx.load(str(src_path))
        simplified, ok = simplify(model)
        if not ok:
            LOG.warning("onnxsim 校验失败，保留原图")
            return False
        _save_with_external_data(simplified, Path(dst_path))
        LOG.info("simplified -> %s", Path(dst_path).name)
        return True
    except Exception as exc:  # noqa: BLE001
        LOG.warning("simplify 失败(%s)，保留原图", exc)
        return False


# --------------------------------------------------------------------------------------
# 图体检
# --------------------------------------------------------------------------------------
def inspect_onnx(path: str | Path, topk: int = 12) -> Dict[str, Any]:
    """统计算子分布与 IO 形状，用于导出报告 / 4bit 覆盖率确认。"""
    import collections

    import onnx

    path = Path(path)
    model = onnx.load(str(path), load_external_data=False)
    ops = collections.Counter(n.op_type for n in model.graph.node)

    def _shape(value_info) -> List[Any]:
        dims: List[Any] = []
        for d in value_info.type.tensor_type.shape.dim:
            dims.append(d.dim_param if d.HasField("dim_param") else d.dim_value)
        return dims

    init_names = {x.name for x in model.graph.initializer}
    info: Dict[str, Any] = {
        "path": str(path),
        "bytes": file_size(path),
        "human": human_size(file_size(path)),
        "opset": [f"{o.domain or 'ai.onnx'}:{o.version}" for o in model.opset_import],
        "num_nodes": len(model.graph.node),
        "num_initializers": len(model.graph.initializer),
        "op_counts": dict(ops.most_common(topk)),
        "inputs": [
            {"name": i.name, "shape": _shape(i)} for i in model.graph.input if i.name not in init_names
        ],
        "outputs": [{"name": o.name, "shape": _shape(o)} for o in model.graph.output],
        "matmul_like": int(ops.get("MatMul", 0) + ops.get("Gemm", 0)),
        "gemm": int(ops.get("Gemm", 0)),
        "matmul": int(ops.get("MatMul", 0)),
        "matmul_nbits": int(ops.get("MatMulNBits", 0)),
        "gather_block_quantized": int(ops.get("GatherBlockQuantized", 0)),
    }
    return info


def print_onnx_report(path: str | Path, title: str = "") -> Dict[str, Any]:
    info = inspect_onnx(path)
    LOG.info("── %s %s", title or Path(path).name, info["human"])
    LOG.info("   opset=%s nodes=%d initializers=%d", info["opset"], info["num_nodes"], info["num_initializers"])
    LOG.info(
        "   MatMul=%d Gemm=%d | MatMulNBits=%d GatherBlockQuantized=%d",
        info["matmul"],
        info["gemm"],
        info["matmul_nbits"],
        info["gather_block_quantized"],
    )
    LOG.info("   inputs=%s", info["inputs"])
    LOG.info("   outputs=%s", info["outputs"])
    if info["gemm"] > 0:
        LOG.warning("   仍有 %d 个 Gemm（不会被 4bit 量化），建议开启 --gemm-to-matmul", info["gemm"])
    return info



