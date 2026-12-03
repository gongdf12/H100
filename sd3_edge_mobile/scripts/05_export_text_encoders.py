"""05 导出三个文本编码器：CLIP-L / CLIP-G / T5-XXL。

口径（必须与 diffusers `StableDiffusion3Pipeline.encode_prompt` 一致）：
  * CLIP 取 `hidden_states[-2]`（即 clip_skip=None 的倒数第二层）+ `text_embeds`(pooled)
  * CLIP-L(hidden 768) 与 CLIP-G(hidden 1280) 输出在特征维拼接 = 2048 → 零填充到 4096
  * T5-XXL 输出 (B, 77, 4096) 与上面的 77 个 CLIP token 在 **token 维** 拼接 = (B, 154, 4096)
  * T5 不带 attention_mask（diffusers 该路径为 None，pad token 0 仍参与注意力）

T5-XXL 是 4.76B 参数：fp32 ONNX ≈ 19GB，导出耗时较久；4bit 后会降到 ~2.6GB。
若内存/磁盘吃紧，可用 `--t5-mode none` 只留 CLIP（质量会明显下降，仅作兜底）。

注意：t5-v1_1-large（d_model=1024）**不能**直接替换 XXL —— SD3 的
joint_attention_dim 固定 4096，维度不符会直接报错，除非另训一个 1024→4096 的适配层。

python scripts/05_export_text_encoders.py
python scripts/05_export_text_encoders.py --models clip_l,clip_g
python scripts/05_export_text_encoders.py --t5-mode none
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from _common import S05, add_common_args, compare_and_log, load_config, save_report, stage, t5_max_length
from sd3_edge.export_onnx import (
    ClipTextEncoderWrapper,
    T5EncoderWrapper,
    export_onnx,
    gemm_to_matmul,
    print_onnx_report,
)
from sd3_edge.reference import Session, _split_clip_output
from sd3_edge.utils import LOG, file_size, human_size

MODELS = {
    "clip_l": {"subfolder": "text_encoder", "kind": "clip", "hidden": 768, "tokenizer": "tokenizer"},
    "clip_g": {"subfolder": "text_encoder_2", "kind": "clip", "hidden": 1280, "tokenizer": "tokenizer_2"},
    "t5": {"subfolder": "text_encoder_3", "kind": "t5", "hidden": 4096, "tokenizer": "tokenizer_3"},
}
PROMPT = "a photo of a cat, cinematic lighting"


def _sample_ids(base: Path, tokenizer_sub: str, kind: str, max_len: int) -> np.ndarray:
    """优先用真实 tokenizer 的 id（能覆盖真实 embedding 行），失败则退回随机 id。"""
    try:
        from sd3_edge.tokenizers_io import load_tokenizers

        toks = load_tokenizers(base, max_len)
        if kind == "clip":
            tok = toks[0] if tokenizer_sub == "tokenizer" else toks[1]
            ids = tok(PROMPT, padding="max_length", max_length=77, truncation=True, return_tensors="np").input_ids
        else:
            tok = toks[2]
            tok.model_max_length = max_len
            ids = tok(
                PROMPT, padding="max_length", max_length=max_len, truncation=True, return_tensors="np"
            ).input_ids
        LOG.info("sample ids from %s: %s...", tokenizer_sub, ids[0, :8].tolist())
        return ids.astype(np.int64)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("tokenizer 不可用(%s)，使用固定随机 id", exc)
        rng = np.random.default_rng(0)
        return rng.integers(0, 1000, size=(1, 77 if kind == "clip" else max_len), dtype=np.int64)



def export_one(name: str, cfg: Dict[str, Any], base: Path, out: Path, args) -> Dict[str, Any]:
    spec = MODELS[name]
    max_len = t5_max_length(cfg)  # T5 用 export.max_sequence_length(256)，不是 CLIP 的 77
    LOG.info("=== %s (%s) ===", name, spec["subfolder"])
    onnx_path = out / f"{name}_fp32.onnx"

    if spec["kind"] == "clip":
        from transformers import CLIPTextModelWithProjection

        te = CLIPTextModelWithProjection.from_pretrained(
            str(base), subfolder=spec["subfolder"], torch_dtype=torch.float32
        )
        wrapper = ClipTextEncoderWrapper(te).eval()
        ids = _sample_ids(base, spec["tokenizer"], "clip", max_len)
        args_tuple = (torch.from_numpy(ids),)
        export_onnx(
            wrapper,
            args_tuple,
            onnx_path,
            input_names=["input_ids"],
            output_names=["hidden_states", "text_embeds"],
            dynamic_axes={"input_ids": {0: "batch"}, "hidden_states": {0: "batch"}, "text_embeds": {0: "batch"}},
            opset=int(cfg["export"].get("opset", 17)),
            exporter=cfg["export"].get("exporter", "ts"),
        )
        with torch.no_grad():
            t_hidden, t_pooled = wrapper(*args_tuple)
        ref = {"hidden_states": t_hidden.numpy(), "text_embeds": t_pooled.numpy()}
        del te, wrapper, t_hidden, t_pooled
    else:
        from transformers import T5EncoderModel

        te = T5EncoderModel.from_pretrained(str(base), subfolder=spec["subfolder"], torch_dtype=torch.float32)
        wrapper = T5EncoderWrapper(te).eval()
        ids = _sample_ids(base, spec["tokenizer"], "t5", max_len)
        args_tuple = (torch.from_numpy(ids),)
        export_onnx(
            wrapper,
            args_tuple,
            onnx_path,
            input_names=["input_ids"],
            output_names=["last_hidden_state"],
            # seq 维必须动态：T5 的 max_sequence_length 由 config 决定（SD3 默认 256），
            # 导出时只用一个长度做 trace，运行时可能是别的长度。
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "last_hidden_state": {0: "batch", 1: "seq"},
            },
            opset=int(cfg["export"].get("opset", 17)),
            exporter=cfg["export"].get("exporter", "ts"),
        )
        with torch.no_grad():
            ref = {"last_hidden_state": wrapper(*args_tuple).numpy()}
        del te, wrapper

    if cfg["export"].get("gemm_to_matmul_text_encoder"):
        gemm_to_matmul(onnx_path, onnx_path)

    info = print_onnx_report(onnx_path, name)
    if info["gemm"]:
        LOG.warning("%s 仍有 %d 个 Gemm（4bit 会跳过这些层）", name, info["gemm"])

    metrics: Dict[str, Any] = {}
    if not args.skip_parity:
        sess = Session(onnx_path, intra_op_threads=args.threads)
        got = sess.run({"input_ids": ids})
        if spec["kind"] == "clip":
            g_hidden, g_pooled = _split_clip_output(got)
            metrics["hidden_states"] = compare_and_log(f"{name}.hidden_states", ref["hidden_states"], g_hidden, 2e-3)
            metrics["text_embeds"] = compare_and_log(f"{name}.text_embeds", ref["text_embeds"], g_pooled, 2e-3)
        else:
            g = list(got.values())[0]
            metrics["last_hidden_state"] = compare_and_log(
                f"{name}.last_hidden_state", ref["last_hidden_state"], g, 2e-3
            )
        del got, ref

    return {
        "name": name,
        "subfolder": spec["subfolder"],
        "onnx": str(onnx_path),
        "bytes": file_size(onnx_path),
        "human": human_size(file_size(onnx_path)),
        "inputs": info["inputs"],
        "outputs": info["outputs"],
        "op_counts": info["op_counts"],
        "metrics": metrics,
        "sample_input_ids": [int(x) for x in ids[0, :16]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--models", default="clip_l,clip_g,t5", help="clip_l,clip_g,t5 的子集")
    parser.add_argument("--t5-mode", default=None, choices=["xxl", "none"], help="覆盖 config.text_encoder.t5_mode")
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    base = Path(cfg["source"]["base_pipeline"])
    out = stage(S05)
    wanted: List[str] = [m.strip() for m in args.models.split(",") if m.strip()]
    t5_mode = (args.t5_mode or cfg["text_encoder"].get("t5_mode", "xxl")).lower()
    if t5_mode in ("none", "off", "disable") and "t5" in wanted:
        LOG.warning("t5_mode=none：跳过 T5-XXL（joint embeds 只有 77 个 CLIP token）")
        wanted.remove("t5")

    report: Dict[str, Any] = {"t5_mode": t5_mode, "models": {}, "metrics": {}}
    for name in wanted:
        if name not in MODELS:
            raise ValueError(f"未知模型 {name}")
        r = export_one(name, cfg, base, out, args)
        report["models"][name] = r
        report["metrics"].update(r.get("metrics", {}))

    te_cfg = cfg["text_encoder"]
    clip_sum = int(te_cfg["clip_l_hidden"]) + int(te_cfg["clip_g_hidden"])
    report["dims"] = {
        "clip_l_hidden": int(te_cfg["clip_l_hidden"]),
        "clip_g_hidden": int(te_cfg["clip_g_hidden"]),
        "clip_concat": clip_sum,
        "joint_attention_dim": int(te_cfg["joint_attention_dim"]),
        "pooled_dim": clip_sum,
        "note": "CLIP-L+CLIP-G 在特征维拼接=2048，零填充到 4096；pooled 拼接=2048 正好等于 pooled_projection_dim",
    }
    save_report(S05, report)
    LOG.info("下一步：python scripts/06_quantize_int4.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

