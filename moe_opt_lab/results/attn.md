# Blockwise hybrid causal mask：四条路径对比

| S | path | ms | peak+GiB | maxdiff | flash | mem_eff | first_call_s |
|---|---|---|---|---|---|---|---|
| 1024 | sdpa_additive | 0.232 | 0.01 | 0.00391 | 0 | 1 | None |
| 1024 | sdpa_is_causal | 0.0721 | 0.008 | None | 1 | 0 | None |
| 1024 | segmented | 0.274 | 0.027 | 0.00391 | 7 | 0 | None |
| 1024 | sdpa_causal_single | 0.0719 | 0.008 | None | 1 | 0 | None |
| 1024 | flex | 0.137 | 0.008 | 0.00391 | 0 | 0 | 1.63 |
| 1024 | fa4 | 0.206 | 0.031 | 0.00391 | 1 | 0 | 2.47 |
| 2048 | sdpa_additive | 0.749 | 0.023 | 0.00391 | 0 | 1 | None |
| 2048 | sdpa_is_causal | 0.222 | 0.016 | None | 1 | 0 | None |
| 2048 | segmented | 0.354 | 0.023 | 0.00391 | 4 | 0 | None |
| 2048 | sdpa_causal_single | 0.214 | 0.016 | None | 1 | 0 | None |
| 2048 | flex | 0.186 | 0.016 | 0.00391 | 0 | 0 | 0.15 |
| 2048 | fa4 | 0.317 | 0.062 | 0.00391 | 1 | 0 | 2.22 |

## kernel 取证（top 3）

- `S=1024` **sdpa_additive**: fmha_cutlassF_bf16_aligned_64x128_rf_sm80(PyTorchMemEffAttention::AttentionKernel<cutlass:x1; void at::native::vectorized_elementwise_kernel<4, at::native::bitwise_not_kernel_cuda(at::x1; void at::native::vectorized_elementwise_kernel<8, at::native::(anonymous namespace)::maskex1
- `S=1024` **sdpa_is_causal**: void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<128, 128, 64, 4, false, falsex1
- `S=1024` **segmented**: void pytorch_flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 128, 4, falsx3; void pytorch_flash::flash_fwd_splitkv_combine_kernel<Flash_fwd_kernel_traits<128, 64, 128,x3; void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native:x4
- `S=1024` **sdpa_causal_single**: void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<128, 128, 64, 4, false, falsex1
- `S=1024` **flex**: triton_tem_fused_0x1
- `S=1024` **fa4**: kernel_cutlass_kernel_flash_attncuteflash_fwd_sm90FlashAttentionForwardSm90_object_at__tenx1; void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native:x3
- `S=2048` **sdpa_additive**: fmha_cutlassF_bf16_aligned_64x128_rf_sm80(PyTorchMemEffAttention::AttentionKernel<cutlass:x1; void at::native::vectorized_elementwise_kernel<4, at::native::bitwise_not_kernel_cuda(at::x1; void at::native::vectorized_elementwise_kernel<8, at::native::(anonymous namespace)::maskex1
- `S=2048` **sdpa_is_causal**: void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<128, 128, 64, 4, false, falsex1
- `S=2048` **segmented**: void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<128, 128, 64, 4, false, falsex4; void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native:x4
- `S=2048` **sdpa_causal_single**: void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<128, 128, 64, 4, false, falsex1
- `S=2048` **flex**: triton_tem_fused_0x1
- `S=2048` **fa4**: kernel_cutlass_kernel_flash_attncuteflash_fwd_sm90FlashAttentionForwardSm90_object_at__tenx1; void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native:x3
