"""载入剪枝后的 .pt（pickle 的 nn.Module 对象）并做架构探测 / 可复现落盘。

为什么不能 `SD3Transformer2DModel.from_pretrained()`：
    pruned_model_0.45.pt 里 24 个 block 的形状并不一致
      - block 0..22 : heads=13, attn_inner=832, ff_inner=3379   (已结构化剪枝)
      - block 23    : heads=24, attn_inner=1536, ff_inner=6144  (未剪)
    diffusers 的 config.json 只有一个全局 `num_attention_heads`，无法表达这种逐块异构，
    所以本工具链以「.pt 反序列化出的 module」为唯一真源，导出 ONNX 时不经过 config 重建。
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List

import torch

from .utils import LOG, describe_file, ensure_dir, human_size, read_json, write_json

MANIFEST_NAME = "transformer_manifest.json"
WEIGHTS_NAME = "transformer_weights.safetensors"


def load_pruned_transformer(
    pt_path: str | Path,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> torch.nn.Module:
    """反序列化 .pt。

    dtype: 剪枝权重本身是 **fp16**（实测 1.438B 参数 / 2.79GB）。CPU 上的 fp16 GEMM 是模拟实现，
           慢且部分算子不支持，所以导出/比对前统一 `.to(torch.float32)`（fp16→fp32 无损）。

    安全提示：`weights_only=False` 会执行 pickle 里的任意代码，只允许对本机可信文件使用。
    这里会先打印 sha256，便于比对/留档。
    """
    pt_path = Path(pt_path)
    if not pt_path.is_file():
        raise FileNotFoundError(pt_path)
    info = describe_file(pt_path)
    LOG.info("loading %s (%s) sha256=%s", pt_path.name, info["human"], info["sha256"])

    module = torch.load(pt_path, map_location=device, weights_only=False)
    if not hasattr(module, "transformer_blocks"):
        raise TypeError(
            f"{pt_path} 反序列化得到 {type(module).__name__}，不含 transformer_blocks；"
            "本工具链只支持直接 torch.save(model) 保存的 SD3Transformer2DModel。"
        )
    if dtype is not None:
        module = module.to(dtype)
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    LOG.info("module dtype=%s params=%d", _dtype_stats(module), sum(p.numel() for p in module.parameters()))
    return module


def _dtype_stats(module: torch.nn.Module) -> Dict[str, int]:
    stats: Dict[str, int] = {}
    for p in module.parameters():
        key = str(p.dtype).replace("torch.", "")
        stats[key] = stats.get(key, 0) + p.numel()
    return stats


def probe_architecture(module: torch.nn.Module, source: str | None = None) -> Dict[str, Any]:
    """逐 block 记录维度，作为 ONNX 侧的形状契约 + Android 侧的 manifest。"""
    blocks: List[Dict[str, Any]] = []
    for idx, blk in enumerate(module.transformer_blocks):
        attn = blk.attn
        to_q = attn.to_q.weight
        # diffusers SD3 FeedForward: net[0] 是激活层的 .proj，net[2] 是输出投影
        ff_in = blk.ff.net[0].proj.weight
        ff_out = blk.ff.net[2].weight
        blocks.append(
            {
                "index": idx,
                "heads": int(getattr(attn, "heads")),
                "attn_inner_dim": int(to_q.shape[0]),
                "attn_input_dim": int(to_q.shape[1]),
                "head_dim": int(to_q.shape[0] // int(getattr(attn, "heads"))),
                "ff_inner_dim": int(ff_in.shape[0]),
                "hidden_dim": int(ff_out.shape[0]),
                "ff_inner_is_block_aligned": bool(int(ff_in.shape[0]) % 64 == 0),
            }
        )

    total_params = sum(p.numel() for p in module.parameters())
    manifest: Dict[str, Any] = {
        "source_pt": source,
        "class": type(module).__name__,
        "total_params": total_params,
        "total_params_b": round(total_params / 1e9, 6),
        "dtype_stats": _dtype_stats(module),
        "num_blocks": len(blocks),
        "blocks": blocks,
        "config": {k: v for k, v in dict(module.config).items() if not k.startswith("_")},
        "notes": [
            "block 0..22 已结构化剪枝(heads=13/ff_inner=3379)，block 23 未剪(heads=24/ff_inner=6144)。",
            "ff_inner=3379 为奇数，MatMulNBits 的 block_size 必须是 >=16 的 2 的幂，"
            "因此导出前需零填充到 3392(=53*64)，该变换数学等价、无精度损失。",
        ],
    }

    ff_dims = sorted({b["ff_inner_dim"] for b in blocks})
    heads = sorted({b["heads"] for b in blocks})
    manifest["summary"] = {
        "distinct_heads": heads,
        "distinct_ff_inner": ff_dims,
        "heterogeneous": len(heads) > 1 or len(ff_dims) > 1,
    }
    return manifest


def save_transformer_artifacts(
    module: torch.nn.Module,
    out_dir: str | Path,
    manifest: Dict[str, Any] | None = None,
    dtype: torch.dtype | None = None,
) -> Dict[str, str]:
    """落一份 safetensors + manifest，作为脱离 .pt 的可复现真源。

    dtype=None 时保留模块原生 dtype（本剪枝权重是 fp16，2.79GB；强转 fp32 会变 5.57GB）。
    """
    out_dir = ensure_dir(out_dir)
    weights_path = out_dir / WEIGHTS_NAME
    manifest_path = out_dir / MANIFEST_NAME

    if manifest is None:
        manifest = probe_architecture(module)
    if dtype is None:
        dtype = next(module.parameters()).dtype

    # safetensors 只接受连续张量，且不能共享存储
    state = {k: v.detach().to(dtype).contiguous().clone() for k, v in module.state_dict().items()}
    try:
        from safetensors.torch import save_file

        save_file(state, str(weights_path))
    except ImportError:  # safetensors 缺失时退化为 torch.save
        LOG.warning("safetensors 未安装，退化用 torch.save")
        weights_path = out_dir / "transformer_fp32.pt"
        torch.save(state, weights_path)

    manifest["weights_file"] = weights_path.name
    manifest["weights_dtype"] = str(dtype).replace("torch.", "")
    manifest["weights_bytes"] = weights_path.stat().st_size
    manifest["weights_human"] = human_size(weights_path.stat().st_size)
    write_json(manifest_path, manifest)
    LOG.info("saved %s (%s) + %s", weights_path.name, human_size(weights_path.stat().st_size), MANIFEST_NAME)
    return {"weights": str(weights_path), "manifest": str(manifest_path)}


def load_manifest(path: str | Path) -> Dict[str, Any]:
    return read_json(path)


def free_module(module: torch.nn.Module | None) -> None:
    if module is None:
        return
    del module
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def check_pt_consistency(module: torch.nn.Module, manifest: Dict[str, Any]) -> bool:
    """确认当前 module 与 manifest 描述的一致（防止拿错权重）。"""
    ok = True
    blocks = manifest.get("blocks", [])
    if len(blocks) != len(module.transformer_blocks):
        LOG.error("block 数不一致: module=%d manifest=%d", len(module.transformer_blocks), len(blocks))
        ok = False
    for b in blocks:
        blk = module.transformer_blocks[b["index"]]
        if int(blk.attn.to_q.weight.shape[0]) != b["attn_inner_dim"]:
            LOG.error("block %d attn dim 不一致", b["index"])
            ok = False
    return ok
