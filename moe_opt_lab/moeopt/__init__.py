"""moeopt: 真实模型上的 MoE / Attention kernel 选型与复现工具。

模块划分：
  * bench        —— CUDA event 计时、峰值显存、吞吐口径
  * kernels      —— grouped GEMM / weight pad / 低秩专家三种实现
  * models       —— Qwen1.5-MoE 的 grouped 化与 LoRAMoE 化
  * attn         —— blockwise hybrid mask 的 SDPA 回退取证与三种 flash 路径
"""

__version__ = "0.1.0"

__all__ = ["bench", "kernels", "models", "attn"]
