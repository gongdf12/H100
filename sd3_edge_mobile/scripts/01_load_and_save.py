"""01 载入剪枝后的 .pt → 架构探测（逐 block 异构维度）→ 落 fp32 safetensors + manifest。

为什么要落 safetensors：
    .pt 是 `torch.save(nn.Module)` 的 pickle，体积随环境变化、且加载需执行代码；
    safetensors + manifest 才是可复现的真源，后续 03/06 只用它做形状校验。

python scripts/01_load_and_save.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

from _common import (
    MANIFEST_NAME,
    S01,
    add_common_args,
    load_config,
    log_file,
    save_report,
    stage,
)
from sd3_edge.checkpoint import (
    check_pt_consistency,
    load_pruned_transformer,
    probe_architecture,
    save_transformer_artifacts,
)
from sd3_edge.utils import LOG, describe_file, read_json


def print_block_table(manifest: dict) -> None:
    LOG.info("── 逐 block 维度（异构是剪枝的直接证据）")
    LOG.info("   blk  heads  attn_inner  head_dim  ff_inner  aligned(64)")
    for b in manifest["blocks"]:
        LOG.info(
            "   %3d  %5d  %10d  %8d  %8d  %s",
            b["index"],
            b["heads"],
            b["attn_inner_dim"],
            b["head_dim"],
            b["ff_inner_dim"],
            "yes" if b["ff_inner_is_block_aligned"] else "NO",
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--pt", default=None, help="覆盖 config.source.pruned_pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pt_path = Path(args.pt or cfg["source"]["pruned_pt"])
    out = stage(S01)

    module = load_pruned_transformer(pt_path)
    manifest = probe_architecture(module, source=str(pt_path))

    # 若上一次的 manifest 还在，先比对，防止"换了权重却沿用旧形状"
    prev_path = out / MANIFEST_NAME
    if prev_path.is_file():
        prev = read_json(prev_path)
        if prev.get("total_params") != manifest["total_params"]:
            LOG.warning(
                "检测到权重变化: total_params %s -> %s（旧的推导产物可能已失效）",
                prev.get("total_params"),
                manifest["total_params"],
            )
        elif not check_pt_consistency(module, prev):
            LOG.warning("与旧 manifest 的逐 block 形状不一致")
        else:
            LOG.info("与已有 manifest 一致，可复用下游产物")

    pt_info = describe_file(pt_path)
    manifest["source_pt_sha256"] = pt_info["sha256"]
    manifest["source_pt_bytes"] = pt_info["bytes"]

    print_block_table(manifest)
    LOG.info(
        "参数量 %.4fB（%d 个参数），dtype=%s",
        manifest["total_params_b"],
        manifest["total_params"],
        manifest["dtype_stats"],
    )
    LOG.info("blocks=%d  heads=%s  ff_inner=%s  heterogeneous=%s",
             manifest["num_blocks"],
             manifest["summary"]["distinct_heads"],
             manifest["summary"]["distinct_ff_inner"],
             manifest["summary"]["heterogeneous"])

    paths = save_transformer_artifacts(module, out, manifest)

    report = {
        "source_pt": str(pt_path),
        "source_pt_sha256": pt_info["sha256"],
        "total_params": manifest["total_params"],
        "total_params_b": manifest["total_params_b"],
        "blocks": manifest["blocks"],
        "summary": manifest["summary"],
        "artifacts": {},
    }
    for key, p in paths.items():
        info = log_file(p, label=key)
        report["artifacts"][key] = {"path": p, "bytes": info.get("bytes"), "sha256": info.get("sha256")}
    save_report(S01, report)

    LOG.info("下一步：python scripts/02_pad_ffn.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
