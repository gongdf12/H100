"""``python -m proftrace <子命令>`` 的入口（等价于 ``proftrace`` 命令行）。"""
from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
