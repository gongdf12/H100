"""attn: blockwise hybrid causal mask 的四种落地方式。

  * masks      —— mask 语义定义（blockwise causal + prefix 双向）与 fp32 数学参考
  * segmented  —— 按 block 分段调用 SDPA，全程走 flash，无需任何 mask 张量
  * flex       —— torch 原生 flex_attention + create_block_mask（JIT mask）
  * fa4        —— FlashAttention-4 CuTe `mask_mod`（JIT 生成 mask 的 SM90 kernel）
"""
