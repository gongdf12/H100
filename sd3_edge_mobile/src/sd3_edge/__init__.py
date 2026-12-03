"""SD3-medium (diff-pruning 0.45) -> Android INT4(W4A16) 部署工具包.

分层：
    checkpoint / pad / attn      —— 把 .pt 变成"可导出"的 torch 模块
    export_onnx / quantize       —— 导出与量化
    calibrate / reference        —— 数值验收与 ORT 全链路参考实现
    tokenizers_io                —— 分词器资源与自检向量
"""
from __future__ import annotations

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "flow_match_schedule",
    "verify_schedule_against_diffusers",
    "assemble_joint_embeds",
    "assemble_pooled",
    "SD3OnnxPipeline",
    "Session",
    "load_pruned_transformer",
    "probe_architecture",
    "save_transformer_artifacts",
    "pad_ffn_to_alignment",
    "set_onnx_attn_processors",
    "export_onnx",
    "gemm_to_matmul",
    "inspect_onnx",
    "quantize_int4",
    "quantize_int8_dynamic",
    "block_sensitivity",
    "load_tokenizers",
    "build_selftest",
    "dump_tokenizer_assets",
]


def _module_of(name: str) -> str | None:
    return _MODULE_OF.get(name)


_MODULE_OF = {
    "flow_match_schedule": "reference",
    "verify_schedule_against_diffusers": "reference",
    "assemble_joint_embeds": "reference",
    "assemble_pooled": "reference",
    "SD3OnnxPipeline": "reference",
    "Session": "reference",
    "load_pruned_transformer": "checkpoint",
    "probe_architecture": "checkpoint",
    "save_transformer_artifacts": "checkpoint",
    "pad_ffn_to_alignment": "pad",
    "set_onnx_attn_processors": "attn",
    "export_onnx": "export_onnx",
    "gemm_to_matmul": "export_onnx",
    "inspect_onnx": "export_onnx",
    "quantize_int4": "quantize",
    "quantize_int8_dynamic": "quantize",
    "block_sensitivity": "calibrate",
    "load_tokenizers": "tokenizers_io",
    "build_selftest": "tokenizers_io",
    "dump_tokenizer_assets": "tokenizers_io",
}


def __getattr__(name: str):
    """惰性导入：`import sd3_edge` 不应该顺带把 torch/diffusers 全拉进来。

    注意必须用 importlib，不能用 `from . import xxx`：
    后者会触发包属性查找 → 又回到 __getattr__ → 无限递归。
    """
    mod_name = _module_of(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod = importlib.import_module(f".{mod_name}", __name__)
    return getattr(mod, name)


