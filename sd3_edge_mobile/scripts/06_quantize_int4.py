"""06 INT4 权重量化（W4A16）+ VAE 定档 + 首轮体积/覆盖率体检。

术语先对齐：
    W4A16 = 权重 4bit 分组量化、激活保持 fp16/fp32。ORT 用 `MatMulNBits` 算子实现，
            运行时把权重反量化成 fp16 再做 GEMM（accuracy_level=4 时内部用 int8 累加）。
    只量化 `MatMul`，所以 05 里已经把所有 `Gemm` 改写成 `MatMul+Add`。

关键参数（来自 config.quant）：
    block_size=64     必须是 >=16 的 2 的幂；FFN 的 K 维已被 02 填到 3392=53*64
    is_symmetric=True 对称量化，权重分布以 0 为中心时误差更小
    accuracy_level=4  MatMulNBits 内部 int8 累加（比 fp32 累加快、比 fp16 精确）
    algo=rtn          逐 block round-to-nearest，无需校准数据

python scripts/06_quantize_int4.py
python scripts/06_quantize_int4.py --only transformer --extra-exclude transformer_blocks.0
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any, Dict, List

from _common import (
    S03,
    S04,
    S05,
    S06,
    add_common_args,
    load_config,
    read_json,
    save_report,
    stage,
    summarize_sizes,
    t5_enabled,
)
from sd3_edge.export_onnx import inspect_onnx
from sd3_edge.quantize import group_nodes_by_scope, quantize_int4, quantize_int8_dynamic
from sd3_edge.utils import LOG, file_size, human_size

ONNX_TARGETS = {
    "transformer": (S03, "transformer_fp32.onnx"),
    "clip_l": (S05, "clip_l_fp32.onnx"),
    "clip_g": (S05, "clip_g_fp32.onnx"),
    "t5": (S05, "t5_fp32.onnx"),
}


def copy_with_sidecar(src: Path, dst: Path) -> Path:
    """搬运 ONNX（含可能的 .data 外置权重）。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    for suffix in (".data", ".onnx_data"):
        side = Path(str(src) + suffix)
        if side.is_file():
            shutil.copy2(side, str(dst) + suffix)
    return dst


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--only", default="all", help="all 或逗号分隔：transformer,clip_l,clip_g,t5,vae")
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--algo", default=None, choices=[None, "default", "rtn", "hqq"])
    parser.add_argument("--accuracy-level", type=int, default=None, help="0=fp32 累加, 4=int8 累加")
    parser.add_argument("--asymmetric", action="store_true", help="改用非对称量化（默认对称）")
    parser.add_argument("--extra-exclude", action="append", default=[], help="额外保持 fp16 的节点名子串，可重复")
    parser.add_argument("--keep-fp16-file", default=None, help="读 08 产出的 keep-fp16 名单（JSON 数组）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    q = cfg["quant"]
    block_size = int(args.block_size or q["block_size"])
    algo = args.algo or q.get("algo", "rtn")
    accuracy_level = int(args.accuracy_level if args.accuracy_level is not None else q.get("accuracy_level", 4))
    is_symmetric = not args.asymmetric and bool(q.get("is_symmetric", True))
    out = stage(S06)

    extra: List[str] = list(args.extra_exclude)
    if args.keep_fp16_file:
        import json

        with open(args.keep_fp16_file, "r", encoding="utf-8") as f:
            extra += json.load(f)
        LOG.info("from %s 追加 keep-fp16: %s", Path(args.keep_fp16_file).name, extra)

    wanted = None if args.only == "all" else [s.strip() for s in args.only.split(",") if s.strip()]

    report: Dict[str, Any] = {
        "block_size": block_size,
        "algo": algo,
        "accuracy_level": accuracy_level,
        "is_symmetric": is_symmetric,
        "extra_exclude": extra,
        "models": {},
        "sizes": {},
    }
    # `--only` 只跑一部分模型时，把上一轮 report.json 里其他模型的结果带过来，
    # 避免"最后一次只跑了 vae，报告里就只剩 vae"。
    prev_path = out / "report.json"
    if prev_path.is_file():
        try:
            prev = read_json(prev_path)
            report["models"].update(prev.get("models", {}))
        except Exception:  # noqa: BLE001
            LOG.warning("旧的 report.json 解析失败，忽略")
    sizes: Dict[str, int] = {}

    # ------------------------------ 4bit 主体 ------------------------------
    for name, (stage_name, filename) in ONNX_TARGETS.items():
        if wanted is not None and name not in wanted:
            continue
        if name == "t5" and not t5_enabled(cfg):
            LOG.info("t5_mode=none，跳过 T5 量化")
            continue
        src = stage(stage_name) / filename
        if not src.is_file():
            LOG.warning("缺少 %s，跳过 %s（先跑对应的导出脚本）", src, name)
            continue

        excludes: List[str] = list(
            q.get("transformer_exclude", []) if name == "transformer" else q.get("text_encoder_exclude", [])
        )
        excludes += extra
        dst = out / f"{name}_int4.onnx"
        rep = quantize_int4(
            src,
            dst,
            block_size=block_size,
            is_symmetric=is_symmetric,
            accuracy_level=accuracy_level,
            algo=algo,
            quantize_gather=bool(q.get("quantize_gather", False)),
            exclude_substrings=[e for e in excludes if e],
        )
        info = inspect_onnx(dst)
        rep["matmul_nbits"] = info["matmul_nbits"]
        rep["matmul_left"] = info["matmul"]
        rep["gather_block_quantized"] = info["gather_block_quantized"]
        rep["op_counts"] = info["op_counts"]
        if name == "transformer":
            import onnx

            rep["scope"] = group_nodes_by_scope(onnx.load(str(dst), load_external_data=False))
        LOG.info(
            "%s: MatMulNBits=%d 残留 MatMul=%d (%s)",
            name,
            info["matmul_nbits"],
            info["matmul"],
            rep["dst_human"],
        )
        report["models"][name] = rep
        sizes[f"{name}_int4.onnx"] = rep["dst_bytes"]

    # ------------------------------ VAE 定档 ------------------------------
    if wanted is None or "vae" in wanted:
        vae_mode = str(q.get("vae", "fp16")).lower()
        src_fp32 = stage(S04) / "vae_decoder_fp32.onnx"
        src_fp16 = stage(S04) / "vae_decoder_fp16.onnx"
        dst = out / "vae_decoder.onnx"
        if vae_mode == "int8":
            rep = quantize_int8_dynamic(src_fp32, dst)
            rep["mode"] = "int8"
        elif vae_mode == "fp16":
            copy_with_sidecar(src_fp16 if src_fp16.is_file() else src_fp32, dst)
            rep = {"mode": "fp16", "src": str(src_fp16), "dst": str(dst), "dst_bytes": file_size(dst)}
        else:
            copy_with_sidecar(src_fp32, dst)
            rep = {"mode": "fp32", "src": str(src_fp32), "dst": str(dst), "dst_bytes": file_size(dst)}
        rep["dst_human"] = human_size(rep["dst_bytes"])
        LOG.info("vae(%s): %s", vae_mode, rep["dst_human"])
        report["models"]["vae"] = rep
        sizes["vae_decoder.onnx"] = rep["dst_bytes"]

    # 体积一律以磁盘上的实际文件为准（--only 时也能给出完整清单）
    for p in sorted(out.glob("*.onnx")):
        sizes[p.name] = file_size(p)
    report["sizes"] = summarize_sizes(sizes)
    LOG.info("4bit 产物合计 %s", report["sizes"]["total_human"])
    save_report(S06, report)
    LOG.info("下一步：python scripts/07_validate_parity.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
