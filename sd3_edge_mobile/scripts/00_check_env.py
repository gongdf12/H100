"""00 环境自检：依赖版本、模型文件、磁盘/内存，跑后面脚本前先过这一关。

python scripts/00_check_env.py
"""
from __future__ import annotations

import argparse
import importlib
import os
import platform
import shutil
from pathlib import Path

from _common import LOG, human_size, load_config, save_report

REQUIRED_PKGS = ("torch", "onnx", "onnxruntime", "transformers", "diffusers", "numpy", "safetensors")
OPTIONAL_PKGS = ("onnxsim", "onnxscript", "PIL")


def _version(mod_name: str) -> str:
    try:
        mod = importlib.import_module(mod_name)
    except ImportError:
        return "MISSING"
    return str(getattr(mod, "__version__", "?"))


def _disk_free(path: Path) -> int:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def _mem_total() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    from _common import CONFIG_PATH

    cfg = load_config(args.config or CONFIG_PATH)
    src = cfg["source"]

    report = {"python": platform.python_version(), "platform": platform.platform(), "packages": {}}
    LOG.info("python %s / %s", report["python"], report["platform"])

    problems = []
    for name in REQUIRED_PKGS:
        v = _version(name)
        report["packages"][name] = v
        if v == "MISSING":
            problems.append(f"缺少必需依赖: {name}（pip install -r requirements-export.txt）")
        else:
            LOG.info("  %-14s %s", name, v)
    for name in OPTIONAL_PKGS:
        v = _version(name)
        report["packages"][name] = v
        LOG.info("  %-14s %s%s", name, v, "" if v != "MISSING" else "  (可选，缺失会自动降级)")

    # ---- 模型文件 ----
    base = Path(src["base_pipeline"])
    pt = Path(src["pruned_pt"])
    per_model = {
        "vae": ["config.json", "diffusion_pytorch_model.safetensors"],
        "text_encoder": ["config.json"],
        "text_encoder_2": ["config.json"],
        "text_encoder_3": ["config.json"],
        "tokenizer": ["vocab.json", "merges.txt"],
        "tokenizer_2": ["vocab.json", "merges.txt"],
        "tokenizer_3": ["tokenizer.json"],
    }
    found = {}
    for sub, files in per_model.items():
        found[sub] = all((base / sub / f).is_file() for f in files)
        if not found[sub]:
            problems.append(f"{base / sub} 不完整（缺少 {[f for f in files if not (base / sub / f).is_file()]}）")
    report["base_pipeline"] = str(base)
    report["subfolders"] = found
    if not pt.is_file():
        problems.append(f"剪枝权重不存在: {pt}")
    else:
        LOG.info("剪枝权重 %s (%s)", pt.name, human_size(pt.stat().st_size))
    report["pruned_pt"] = str(pt)

    # ---- 资源 ----
    free_disk = _disk_free(base)
    mem = _mem_total()
    report["disk_free_bytes"] = free_disk
    report["mem_total_bytes"] = mem
    report["cpu_count"] = os.cpu_count()
    LOG.info("CPU %s 核 / RAM %s / %s 可用磁盘", report["cpu_count"], human_size(mem), human_size(free_disk))

    # 全链路最坏情况：fp32 ONNX(T5 19GB) + 4bit + oracle，留 60GB 余量
    need = 60 * (1 << 30)
    if free_disk < need:
        problems.append(f"磁盘剩余 {human_size(free_disk)}，建议 >= {human_size(need)}")
    if mem < 64 * (1 << 30):
        problems.append(f"内存 {human_size(mem)}，导出 T5-XXL fp32 建议 >= 64GB（可用 --t5-mode none 降级）")

    try:
        import torch

        if torch.cuda.is_available():
            free_vram, total_vram = torch.cuda.mem_get_info()
            LOG.info(
                "GPU %s / VRAM %.1fGB 可用 / %.1fGB 总",
                torch.cuda.get_device_name(0),
                free_vram / 2**30,
                total_vram / 2**30,
            )
            report["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass

    report["problems"] = problems
    report["ok"] = not problems
    save_report("00_env", report)

    if problems:
        LOG.error("环境自检未通过：")
        for p in problems:
            LOG.error("  - %s", p)
        return 1
    LOG.info("环境自检通过 ✔")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
