"""通用小工具：日志、JSON、sha256、体积格式化、计时。"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

LOGGER_NAME = "sd3_edge"


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


LOG = get_logger()


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | os.PathLike, obj: Any, indent: int = 2) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
        f.write("\n")
    return p


def sha256_file(path: str | os.PathLike, chunk_size: int = 1 << 23) -> str:
    """流式计算 sha256，避免 3GB 文件一次性读入内存。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def human_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:.2f}{unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.2f}PB"


def file_size(path: str | os.PathLike) -> int:
    p = Path(path)
    if not p.exists():
        return 0
    # ONNX 外置权重文件也要算进去（torch 导出 <name>.onnx.data，onnx.save 导出 <name>.onnx.data 亦然）
    total = p.stat().st_size
    seen = set()
    for suffix in (".data", ".onnx_data"):
        side = p.with_name(p.name + suffix)
        if side.is_file() and side.name not in seen:
            seen.add(side.name)
            total += side.stat().st_size
    return total


def describe_file(path: str | os.PathLike) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False}
    return {
        "path": str(p),
        "exists": True,
        "bytes": file_size(p),
        "human": human_size(file_size(p)),
        "sha256": sha256_file(p),
    }


class Timer:
    """with Timer("export") as t: ... ; t.elapsed"""

    def __init__(self, label: str, logger: Optional[logging.Logger] = None) -> None:
        self.label = label
        self.logger = logger or LOG
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        self.logger.info(">>> %s ...", self.label)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.elapsed = time.perf_counter() - self._t0
        status = "failed" if exc_type else "done"
        self.logger.info("<<< %s %s in %.2fs", self.label, status, self.elapsed)


def fmt_shapes(mapping: Dict[str, Iterable[int] | Any]) -> str:
    parts = []
    for k, v in mapping.items():
        try:
            parts.append(f"{k}={tuple(v)}")
        except TypeError:
            parts.append(f"{k}={v}")
    return " ".join(parts)
