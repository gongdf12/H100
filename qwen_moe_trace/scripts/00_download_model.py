#!/usr/bin/env python3
"""下载千问（Qwen）系列中**总参数最小**的 MoE 模型。

选型依据（2026-11 核实）：
    Qwen1.5-MoE-A2.7B-Chat  total 14.3B / activated 2.7B / 24 层 / 60 experts / top-4
        -> 千问 MoE 家族里总参数最小（对比 Qwen2-57B-A14B、Qwen3-30B-A3B、Qwen3-235B-A22B）
        -> bf16 权重约 28.6 GB（8 个 safetensors 分片）

网络现状：huggingface.co 直连超时，modelscope.cn 可用 -> 默认走 ModelScope。

用法:
    python scripts/00_download_model.py                       # 默认下到 /home/gdf/models/Qwen1.5-MoE-A2.7B-Chat
    python scripts/00_download_model.py --workers 8 --dest /data/models/qwen-moe
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
DEFAULT_DEST = "/home/gdf/models/Qwen1.5-MoE-A2.7B-Chat"
EXPECTED_BYTES = 28_600_000_000  # 28.6 GB，用于下载前磁盘余量检查


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}PB"


def check_disk(dest: Path, need: int) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest).free
    print(f"[disk] {dest} free={human(free)} need={human(need)}", flush=True)
    if free < need * 1.05:
        sys.exit(f"磁盘不足: 需要 {human(need * 1.05)}，剩余 {human(free)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="下载千问最小 MoE 模型（走 ModelScope）")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="ModelScope model id")
    ap.add_argument("--dest", default=DEFAULT_DEST, help="本地落盘目录（local_dir）")
    ap.add_argument("--workers", type=int, default=8, help="分片并发下载线程数")
    ap.add_argument("--revision", default="master")
    args = ap.parse_args()

    dest = Path(args.dest).expanduser()
    check_disk(dest, EXPECTED_BYTES)

    from modelscope import snapshot_download  # 延迟导入，便于 --help 无需装 modelscope

    t0 = time.time()
    print(f"[ms] snapshot_download({args.model!r}) -> {dest} workers={args.workers}", flush=True)
    path = snapshot_download(
        args.model,
        revision=args.revision,
        local_dir=str(dest),
        max_workers=args.workers,
        enable_file_lock=True,
    )
    dt = time.time() - t0
    root = Path(path)
    files = sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: -p.stat().st_size)
    total = sum(p.stat().st_size for p in files)
    print(f"\n[done] {root}  files={len(files)}  total={human(total)}  用时={dt / 60:.1f} min", flush=True)
    for p in files[:10]:
        print(f"    {human(p.stat().st_size):>10}  {p.relative_to(root)}", flush=True)

    # 简单完整性校验：分片数 + config.json 关键字段
    import json

    cfg_path = root / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
        keys = ("architectures", "num_hidden_layers", "num_experts", "num_experts_per_tok", "torch_dtype")
        print("[config]", {k: cfg.get(k) for k in keys}, flush=True)
    shards = list(root.glob("*.safetensors"))
    idx = root / "model.safetensors.index.json"
    if idx.is_file():
        n = len(json.loads(idx.read_text()).get("weight_map", {}))
        print(f"[check] safetensors 分片={len(shards)}  index 权重条目={n}", flush=True)
    print("\n下一步: python scripts/01_capture_trace.py --model", dest, flush=True)


if __name__ == "__main__":
    main()
