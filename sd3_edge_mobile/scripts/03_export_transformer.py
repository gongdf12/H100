"""03 导出 transformer（MMDiT）为 ONNX fp32。

导出前必须做的两件事：
    1. FFN 维度零填充到 block_size 的倍数（否则 4bit 量化会踩坑）
    2. 把所有 `diffusers.Attention` 换成 OnnxAttentionProcessor
       —— 原生的 `AttnProcessor2_0` 走 `F.scaled_dot_product_attention`，导出后是
          `Attention` 这个不透明算子（端侧 ORT 没有、也无法被量化），必须手工展开成
          MatMul → Softmax → MatMul。

本脚本给出三条数值证据：
    A. OnnxAttentionProcessor vs 原生 AttnProcessor2_0 的整网输出差（应 ~1e-6）
    B. torch vs ONNX(fp32) 的整网输出差（应 ~1e-5）
    C. 图上 MatMul/Gemm/Attention 计数（Gemm>0 或 Attention>0 都要报警）

python scripts/03_export_transformer.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from _common import (
    S03,
    add_common_args,
    compare_and_log,
    joint_seq_len,
    latent_hw,
    load_config,
    save_report,
    stage,
)
from sd3_edge.attn import assert_processors_installed, set_onnx_attn_processors
from sd3_edge.calibrate import make_transformer_feeds
from sd3_edge.checkpoint import load_pruned_transformer
from sd3_edge.export_onnx import (
    SD3TransformerWrapper,
    export_onnx,
    gemm_to_matmul,
    print_onnx_report,
    set_env_for_export,
)
from sd3_edge.pad import pad_ffn_to_alignment
from sd3_edge.reference import Session
from sd3_edge.utils import LOG, file_size, human_size


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--pt", default=None)
    parser.add_argument("--opset", type=int, default=None)
    parser.add_argument("--exporter", default=None, choices=[None, "ts", "dynamo"])
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--skip-parity", action="store_true", help="只导出，不做数值比对（快）")
    args = parser.parse_args()

    set_env_for_export()
    cfg = load_config(args.config)
    exp, quant, te = cfg["export"], cfg["quant"], cfg["text_encoder"]
    pt_path = Path(args.pt or cfg["source"]["pruned_pt"])
    opset = int(args.opset or exp.get("opset", 17))
    exporter = args.exporter or exp.get("exporter", "ts")
    out = stage(S03)
    onnx_path = out / "transformer_fp32.onnx"

    # ---------------- 载入 + 填充 ----------------
    module = load_pruned_transformer(pt_path, dtype=torch.float32)
    pad_report = pad_ffn_to_alignment(module, block_size=int(quant["block_size"]), verify=True)

    feeds = make_transformer_feeds(
        seed=args.seed,
        latent_hw=latent_hw(cfg),
        seq_len=joint_seq_len(cfg),
        joint_dim=int(te["joint_attention_dim"]),
        pooled_dim=int(te["pooled_projection_dim"]),
    )
    torch_feeds = {k: torch.from_numpy(v) for k, v in feeds.items()}

    # ---------------- A. processor 等价性 ----------------
    metrics = {}
    if not args.skip_parity:
        with torch.no_grad():
            ref_default = module(**torch_feeds, return_dict=False)[0].numpy()
        LOG.info("native AttnProcessor2_0 forward done")
    n_attn = set_onnx_attn_processors(module)
    assert_processors_installed(module)
    if not args.skip_parity:
        with torch.no_grad():
            ref_onnx_proc = module(**torch_feeds, return_dict=False)[0].numpy()
        metrics["attn_processor"] = compare_and_log(
            "onnx_proc_vs_native", ref_default, ref_onnx_proc, threshold=1e-4
        )
        del ref_default, ref_onnx_proc

    # ---------------- B. 导出 ----------------
    wrapper = SD3TransformerWrapper(module).eval()
    args_tuple = (
        torch_feeds["hidden_states"],
        torch_feeds["encoder_hidden_states"],
        torch_feeds["pooled_projections"],
        torch_feeds["timestep"],
    )
    dynamic_axes = {
        "hidden_states": {0: "batch"},
        "encoder_hidden_states": {0: "batch", 1: "seq"},
        "pooled_projections": {0: "batch"},
        "timestep": {0: "batch"},
        "velocity": {0: "batch"},
    }
    if exp.get("dynamic_hw"):
        dynamic_axes["hidden_states"].update({2: "height", 3: "width"})
        dynamic_axes["velocity"].update({2: "height", 3: "width"})

    export_onnx(
        wrapper,
        args_tuple,
        onnx_path,
        input_names=["hidden_states", "encoder_hidden_states", "pooled_projections", "timestep"],
        output_names=["velocity"],
        dynamic_axes=dynamic_axes,
        opset=opset,
        exporter=exporter,
    )

    if exp.get("gemm_to_matmul_transformer"):
        gemm_to_matmul(onnx_path, onnx_path)

    info = print_onnx_report(onnx_path, "transformer")
    if info["gemm"]:
        LOG.warning("transformer 里仍有 %d 个 Gemm —— 会被 4bit 静默跳过", info["gemm"])

    # ---------------- B2. ONNX vs torch ----------------
    if not args.skip_parity:
        with torch.no_grad():
            ref_torch = wrapper(*args_tuple).numpy()
        sess = Session(onnx_path, intra_op_threads=args.threads)
        got = list(sess.run(feeds).values())[0]
        metrics["onnx_fp32"] = compare_and_log("onnx_fp32_vs_torch", ref_torch, got, threshold=1e-3)
        del ref_torch, got

    report = {
        "onnx": str(onnx_path),
        "bytes": file_size(onnx_path),
        "human": human_size(file_size(onnx_path)),
        "opset": opset,
        "exporter": exporter,
        "inputs": info["inputs"],
        "outputs": info["outputs"],
        "op_counts": info["op_counts"],
        "attention_modules": n_attn,
        "pad": pad_report,
        "metrics": metrics,
        "feeds": {k: list(v.shape) for k, v in feeds.items()},
    }
    save_report(S03, report)
    LOG.info("下一步：python scripts/04_export_vae.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
