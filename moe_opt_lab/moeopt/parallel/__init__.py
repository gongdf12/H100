"""多卡并行相关：目前只有 DeepSpeed ZeRO 封装（把参数/梯度/优化器状态移出单卡瓶颈）。"""
from . import ds_zero  # noqa: F401

__all__ = ["ds_zero"]
