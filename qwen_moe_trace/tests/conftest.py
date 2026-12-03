"""pytest 配置：让 `pytest` 无需 PYTHONPATH 也能 import proftrace（src 布局）。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
