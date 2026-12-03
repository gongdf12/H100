"""脚本公共前置：把 src/ 放进 sys.path、读配置、约定输出目录。

所有脚本都可以独立运行：
    python scripts/01_load_and_save.py
    python scripts/03_export_transformer.py --exporter ts
    python scripts/06_quantize_int4.py --extra-exclude transformer_blocks.0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sd3_edge.utils import (  # noqa: E402  (必须在 sys.path 调整之后)
    LOG,
    describe_file,
    ensure_dir,
    human_size,
    read_json,
    write_json,
)

CONFIG_PATH = ROOT / "configs" / "export_sd3_pruned.json"
OUT_ROOT = ROOT / "out"

# ---- 各阶段输出目录（脚本之间靠这些路径串起来） ----
S01 = "01_fp32_reference"
S02 = "02_padded"
S03 = "03_transformer_onnx"
S04 = "04_vae_onnx"
S05 = "05_text_onnx"
S06 = "06_int4"
S07 = "07_parity"
S08 = "08_bench"
S09 = "09_android_assets"
S10 = "10_tokenizer"

MANIFEST_NAME = "transformer_manifest.json"


# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------
def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    p = Path(path) if path else CONFIG_PATH
    if not p.is_file():
        raise FileNotFoundError(f"配置文件不存在: {p}")
    cfg = read_json(p)
    cfg["_config_path"] = str(p)
    return cfg


def sampling_params(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """把 config.sampling 归一化成 flow_match_schedule 的参数名（外加 guidance_scale）。"""
    s = cfg.get("sampling", {})
    return {
        "num_inference_steps": int(s.get("num_inference_steps", 28)),
        "guidance_scale": float(s.get("guidance_scale", 4.5)),
        "shift": float(s.get("shift", 3.0)),
        "num_train_timesteps": int(s.get("num_train_timesteps", 1000)),
        "sigma_max_raw": float(s.get("sigma_max_raw", s.get("sigma_max", 1.0))),
        "sigma_min_raw": float(s.get("sigma_min_raw", s.get("sigma_min", 0.001))),
    }


def latent_hw(cfg: Dict[str, Any]) -> int:
    res = int(cfg["export"]["resolution"])
    vsf = int(cfg["export"]["vae_scale_factor"])
    if res % vsf != 0:
        raise ValueError(f"resolution={res} 不能被 vae_scale_factor={vsf} 整除")
    return res // vsf


def joint_seq_len(cfg: Dict[str, Any]) -> int:
    """encoder_hidden_states 的 token 数：CLIP 77 + T5 max_length（t5_mode=none 时只有 77）。"""
    msl = int(cfg["export"].get("max_sequence_length", 77))
    if str(cfg.get("text_encoder", {}).get("t5_mode", "xxl")).lower() in ("none", "off", "disable"):
        return msl
    return msl * 2


def t5_enabled(cfg: Dict[str, Any]) -> bool:
    return str(cfg.get("text_encoder", {}).get("t5_mode", "xxl")).lower() not in (
        "none",
        "off",
        "disable",
    )


def t5_max_length(cfg: Dict[str, Any]) -> int:
    """T5 的 token 数 = `export.max_sequence_length`（SD3 默认 256）。

    注意不要误用 `text_encoder.tokenizer_max_length`（那是 CLIP 的 77）：
    joint 序列 = 77(CLIP) + 256(T5) = 333，与 diffusers pipeline 的
    `max_sequence_length=256` 默认值对齐，用错会得到 154 的 context，图像明显不同。
    """
    return int(cfg["export"].get("max_sequence_length", 256))


# --------------------------------------------------------------------------------------
# 目录 / 报告
# --------------------------------------------------------------------------------------
def stage(name: str) -> Path:
    return ensure_dir(OUT_ROOT / name)


def stage_path(name: str, *parts: str) -> Path:
    return stage(name).joinpath(*parts)


def save_report(name: str, payload: Dict[str, Any], filename: str = "report.json") -> Path:
    return write_json(stage(name) / filename, payload)


# --------------------------------------------------------------------------------------
# 命令行
# --------------------------------------------------------------------------------------
def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", default=str(CONFIG_PATH), help="链路配置文件（默认 configs/export_sd3_pruned.json）")
    parser.add_argument("--threads", type=int, default=8, help="ORT CPU intra_op 线程数")
    return parser


def require_files(paths: Sequence[str | Path], hint: str = "") -> None:
    missing = [str(Path(p)) for p in paths if not Path(p).is_file()]
    if missing:
        msg = "缺少输入文件：\n  " + "\n  ".join(missing)
        if hint:
            msg += f"\n提示：{hint}"
        raise FileNotFoundError(msg)


def log_file(path: str | Path, label: str = "") -> Dict[str, Any]:
    info = describe_file(path)
    if info.get("exists"):
        LOG.info("%s%s (%s) sha256=%s", f"{label} " if label else "", Path(path).name, info["human"], info["sha256"][:16])
    return info


def summarize_sizes(items: Dict[str, int]) -> Dict[str, Any]:
    total = sum(items.values())
    return {
        "bytes": items,
        "human": {k: human_size(v) for k, v in items.items()},
        "total_bytes": total,
        "total_human": human_size(total),
    }


def compare_and_log(name: str, ref, cand, threshold: Optional[float] = None) -> Dict[str, Any]:
    """比对两个数组并打印指标；threshold 是 rel_l2 的上限，超了抛异常。"""
    from sd3_edge.calibrate import compare_arrays, format_metrics

    m = compare_arrays(ref, cand, name)
    LOG.info(format_metrics(m))
    if threshold is not None and m["rel_l2"] > threshold:
        raise RuntimeError(f"{name}: rel_l2={m['rel_l2']:.3e} 超过阈值 {threshold:.1e}")
    return m
