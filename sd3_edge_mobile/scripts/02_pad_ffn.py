"""02 FFN 零填充：3379 → 3392（53*64），并就绪"整网等价性"证据。

为什么必须填：ORT 的 4bit 权重-only 量化（MatMulNBits）要求 block_size 是 >=16 的 2 的幂，
FFN 隐藏维 3379 是奇数 → 末块残片 + 走慢路径，甚至被量化器拒绝。

填充为什么无损：
    W1 追加 pad 行零、b1 追加 pad 个零；W2 追加 pad 列零。
    gelu(0)=0（精确），所以新增通道对输出贡献恒为 0 → y 逐位不变。

本脚本做三重校验：
    1. 逐 block 随机输入校验（pad.py 内置）
    2. 整网真实输入前向：填充前 vs 填充后，max|diff| 必须 ~0
    3. 填充后所有 ff_inner 均能被 block_size 整除

python scripts/02_pad_ffn.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from _common import (
    MANIFEST_NAME,
    S02,
    add_common_args,
    joint_seq_len,
    latent_hw,
    load_config,
    save_report,
    stage,
)
from sd3_edge.calibrate import make_transformer_feeds, max_abs, rel_l2
from sd3_edge.checkpoint import load_pruned_transformer, probe_architecture, save_transformer_artifacts
from sd3_edge.pad import pad_ffn_to_alignment
from sd3_edge.utils import LOG, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--pt", default=None)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--save-weights", action="store_true", help="额外落一份填充后的 safetensors（+5.6GB）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pt_path = Path(args.pt or cfg["source"]["pruned_pt"])
    block_size = int(cfg["quant"]["block_size"])
    out = stage(S02)

    module = load_pruned_transformer(pt_path, dtype=torch.float32)
    before = probe_architecture(module, source=str(pt_path))

    # ---- 整网参考前向（填充前）----
    feeds = make_transformer_feeds(
        seed=args.seed,
        latent_hw=latent_hw(cfg),
        seq_len=joint_seq_len(cfg),
        joint_dim=int(cfg["text_encoder"]["joint_attention_dim"]),
        pooled_dim=int(cfg["text_encoder"]["pooled_projection_dim"]),
    )
    torch_feeds = {k: torch.from_numpy(v) for k, v in feeds.items()}
    with torch.no_grad():
        ref = module(**torch_feeds, return_dict=False)[0].numpy().copy()
    LOG.info("padded-before forward ok, output %s", ref.shape)

    # ---- 填充 ----
    pad_report = pad_ffn_to_alignment(module, block_size=block_size, verify=True)

    # ---- 整网前向（填充后）----
    with torch.no_grad():
        after_out = module(**torch_feeds, return_dict=False)[0].numpy()
    diff_abs = max_abs(ref, after_out)
    diff_rel = rel_l2(ref, after_out)
    LOG.info("整网等价性: max|diff|=%.3e  rel_l2=%.3e", diff_abs, diff_rel)
    if diff_abs > 1e-4:
        raise RuntimeError(f"填充改变了整网输出（max|diff|={diff_abs:.3e}），终止")

    after = probe_architecture(module, source=str(pt_path))
    bad = [b["index"] for b in after["blocks"] if b["ff_inner_dim"] % block_size]
    if bad:
        raise RuntimeError(f"以下 block 的 ff_inner 仍未对齐 {block_size}: {bad}")

    after["padded"] = pad_report
    after["pre_pad_summary"] = before["summary"]
    after["notes"] = list(after.get("notes", [])) + [
        f"FFN 已零填充到 {block_size} 的整数倍（3379 -> 3392），数学等价，供 MatMulNBits block_size 使用。"
    ]
    if args.save_weights:
        paths = save_transformer_artifacts(module, out, after)
    else:
        # 03 会从 .pt 重新填充后导出，这里只留 manifest（省 5.6GB 磁盘）
        paths = {"manifest": str(write_json(out / MANIFEST_NAME, after))}
    LOG.info("padded manifest -> %s", paths["manifest"])

    LOG.info("after pad: ff_inner=%s", sorted({b["ff_inner_dim"] for b in after["blocks"]}))
    for b in after["blocks"][:3]:
        LOG.info("   blk %2d heads=%d ff_inner=%d", b["index"], b["heads"], b["ff_inner_dim"])

    report = {
        "source_pt": str(pt_path),
        "block_size": block_size,
        "padded_blocks": pad_report["padded_blocks"],
        "per_block_verify_max_abs_diff": pad_report["max_abs_diff"],
        "whole_model_before_after": {"max_abs": diff_abs, "rel_l2": diff_rel, "output_shape": list(ref.shape)},
        "pre_pad": {"distinct_ff_inner": before["summary"]["distinct_ff_inner"], "total_params": before["total_params"]},
        "post_pad": {"distinct_ff_inner": after["summary"]["distinct_ff_inner"], "total_params": after["total_params"]},
        "artifacts": {k: str(v) for k, v in paths.items()},
    }
    save_report(S02, report)
    LOG.info("下一步：python scripts/03_export_transformer.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
