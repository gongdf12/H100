"""kernels: 专家分组矩阵乘的三种落地方式。

  * grouped_gemm  —— 变长分组（`torch._grouped_mm`，等价 Megablocks/DeepGEMM 的语义）
  * weight_pad    —— rank 补零 + capacity 补齐后单次 bmm
  * lora_experts  —— 小 rank / 少专家的 LoRAMoE，一次跑遍三种实现
"""
