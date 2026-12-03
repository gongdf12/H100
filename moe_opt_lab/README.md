# moe_opt_lab —— MoE / 注意力优化的真机复现

在真实 **Qwen1.5-MoE-A2.7B-Chat**（14.32B / 24 层 / 60 专家 top-4 + shared expert）上，
复现三条与 MoE、注意力相关的优化，并把每个数字的取证、口径、失败点一起落盘。
当前环境：**NVIDIA H100 PCIe（SM9.0, 79.2GiB）**、
torch 2.9.1+cu128、CUDA 12.8、flash-attn-4 4.0.0b39。
验收门通过 **8/8**，逐条判定见 [`results/REPORT.md`](results/REPORT.md)。

## 三条优化分别是什么

| 优化 | 做法 | 关键文件 |
|---|---|---|
| 标准 MoE 用 GroupedGeMM | router → sort/permute → `gate_up` 一次 grouped → silu → `down` 一次 grouped → scatter-add，替掉 HF 每层 180 个小 GEMM | `moeopt/models/qwen_moe_grouped.py` |
| LoRAMoE 用 Weight Pad | 专家权重堆成单 buffer、rank 16→64 补零、capacity 等长补齐、单次 `bmm` | `moeopt/kernels/weight_pad.py` |
| Blockwise hybrid mask 走 flash | 分段 flash / flex_attention / FA4 `mask_mod`，避免加性 mask 把 SDPA 打回 mem-efficient | `moeopt/attn/` |

## 实测结论（本机）

| 声明 | 本机实测 | 判定 | 证据 |
|---|---|---|---|
| 标准 MoE：GroupedGeMM 把 tok/s 从 41.4 提到 95.2（2.30×） | 1921.1 → 9686.2 tok/s（5.04×，batch=5 seq=512） | 复现（机制一致，倍数更高） | 单步 kernel 数 78079 → 6090；<5us kernel 48402 → 1262 |
| 标准 MoE：显存上限从 batch 5 提到 batch 8 | hf=12 → grouped=12（seq=512，AdamW 全参，2 卡 ZeRO） | 未复现 | 2 卡 DeepSpeed ZeRO-2(offload_optimizer=True) + AdamW 全参，每卡固定开销 27.31GiB（只剩 bf16 参数）；seq=512：hf 到 batch 12（峰值 66.29GiB），grouped 到 batch 12（峰值 66.14GiB）；每个 token 的激活 hf 6.11MB / grouped 6.23MB（每多一个 batch +3.06 / +3.12GiB），grouped 每 token 反而多 2.0%；要让上限从 5 涨到 8（同预算）每 token 得省 37.5%，实测只有 2.0%；预算归一：钉在 hf 刚好到 5 的 44.3GiB 上，grouped 到 5.1；两条实现保存下来给反向的中间张量是同一份 [tokens×top_k, hidden]，HF 的逐专家临时张量用完即释放，所以激活（和碎片）几乎相同 —— 5→8 那种量级的差异更可能来自把专家补齐到 capacity 的基线实现，而不是这一层；单卡 SGD 对照（02）：hf 上限 8 / grouped 8 —— 这一档测不出差别，梯度常驻卡上时峰值被"参数 26.7 + 梯度 26.7 = 53.5GiB"这个常量钉住，激活被整个盖住（batch 8 实测 55.3 ≈ 53.5+1.9） |
| LoRAMoE：Weight Pad 把 61.5 提到 117.6 tok/s（1.91×） | loop=11989.0 tok/s(1.00×)；grouped=22021.8 tok/s(1.84×)；pad=17910.9 tok/s(1.49×)（E=4, r=16, top_k=2, batch=4, seq=512） | 部分复现 | 瓶颈是每层固定开销（sort/capacity/scatter）：均衡路由下 pad 用静态 capacity、与专家数无关；倾斜路由必须付一次 host 同步，收益被吃掉 |
| 注意力：blockwise hybrid mask 让 SDPA 回退 mem-efficient（慢 3.3×），改用 flash 路径修复 | S=2048：sdpa+additive=0.749ms，segmented=0.354ms（2.11×），fa4=0.317ms（2.36×） | 复现 | kernel 取证：{"baseline_uses_mem_efficient": true, "segmented_no_mem_efficient": true, "segmented_within_tol": true, "flex_no_mem_efficient": true, "flex_within_tol": true, "fa4_no_mem_efficient": true, "fa4_within_tol": true} |

## 2 卡 + DeepSpeed ZeRO：把 batch 天花板重新变成可测量的问题

单卡 80GiB 跑 14.32B 的全参 AdamW 需要 **213GiB**（bf16 参数 26.7 + bf16 梯度 26.7 + fp32 master 53.3 + m,v 106.7），
根本放不下；而退化成 SGD 时，"参数+梯度 = 53.5GiB"这个常量会把峰值钉死，激活优化带来的差异被整个盖住
（02 里两条实现都"卡在 batch 8"，其实 55.3GiB ≈ 53.5 + 1.9，激活没露头）。
`scripts/06_ds_zero_batch_ceiling.py` 用 **2 卡 + ZeRO-2 + offload_optimizer=cpu** 把这些
与 batch 无关的状态全部搬到 CPU/另一张卡上，只剩 **27.3GiB/卡** 的固定开销，剩下 50GiB 全留给激活 ——
这时 batch 上限才真正由"每 token 的激活"决定，`5→8` 这条声明也才第一次变得可测。
**实测结果（batch 上限）—— seq=512：hf 12 / grouped 12，seq=2048：hf 3 / grouped 3；seq=512 每 token 激活 hf 6.11MB / grouped 6.23MB（grouped 反而多 2.0%）。**
也就是说天花板确实换成了激活，但两条实现的激活几乎相等（给反向存的是同一份 `[tokens×top_k, hidden]`，
HF 逐专家路径的临时张量用完即释放），`5→8` 在本机不成立 —— 详见 `results/REPORT.md` 6b 节。

顺带解决了三个工程坑（都在 `moeopt/parallel/ds_zero.py`）：

1. `zero_force_ds_cpu_optimizer=False` —— 用 `torch.optim.AdamW` 作为 client optimizer，
   否则 DeepSpeed 会强行换成自己的 CPU Adam（比 torch 的实现慢一档）；
2. 两卡可用显存不一致（比如另一张卡被别的进程占着）时，扫描会在"一卡 OOM、另一卡还在算"处挂死：
   `equalize_free_memory()` 先在两卡间对齐可用显存（ballast 张量），保证同时 OOM；
3. 优化器步的暂存与 batch 无关 —— 扫描点只跑 fwd+bwd，完整 step 的峰值/耗时单独标定一次，
   否则 14B 参数的 CPU AdamW 会把每个扫描点拖成 ~2 分钟。

| 实现 | seq | batch 上限 | 上限点峰值GiB | 每 token 激活MB | 固定开销GiB |
|---|---|---|---|---|---|
| hf | 512 | 12 | 66.3 | 6.11 | 27.2 |
| hf | 2048 | 3 | 66.3 | 6.51 | 27.2 |
| grouped | 512 | 12 | 66.1 | 6.23 | 27.3 |
| grouped | 2048 | 3 | 66.1 | 6.46 | 27.3 |

（2 卡 ZeRO-2 + CPU offload 跑**全参 AdamW**，否则单卡要 213GiB；扫描点只跑 fwd+bwd，完整 step 的额外峰值见 `results/REPORT.md` 6b 节，与 batch 无关。上限由 token 数而非实现决定：两条实现的每 token 激活差在几个百分点内（grouped 并不更省显存），它省的是 kernel 数/时间。）

## 一键运行

```bash
python -m venv --system-site-packages .venv   # 复用系统 torch，避免重装 26G
.venv/bin/pip install ninja einops nvidia-cutlass-dsl apache-tvm-ffi torch-c-dlpack-ext quack-kernels
.venv/bin/pip install ./flash_attn_4-4.0.0b39-py3-none-any.whl   # FA4 CuTe（可选）
.venv/bin/pip install deepspeed                                  # 06 需要（2 卡 ZeRO）
bash run_all.sh                                 # 00→06，结果全部落 results/
SKIP_DS=1 bash run_all.sh                        # 只有一张卡时跳过 06
```

## 目录

```
moeopt/bench.py                 计时/显存/吞吐/kernel 归类的唯一口径
moeopt/kernels/grouped_gemm.py  _grouped_mm 封装 + permute + 参考实现
moeopt/kernels/weight_pad.py    rank pad + capacity pad + 等长 bmm
moeopt/kernels/lora_experts.py  LowRankMoE：loop/grouped/pad 三实现共享参数
moeopt/models/                  Qwen2MoeSparseMoeBlock 的 grouped 化与 LoRAMoE 化
moeopt/attn/                    mask 语义 + 分段 flash + flex + FA4 mask_mod
moeopt/parallel/ds_zero.py      DeepSpeed ZeRO-2 + CPU offload 封装、显存拉平、峰值快照
scripts/00..06                  环境→微基准→端到端→注意力→2 卡天花板→报告
tests/                          数值一致性测试（pytest）
results/                        env/micro/attn/e2e/ds_zero JSON + md + REPORT.md
```

## 口径

- 延迟：`torch.cuda.Event`，warmup 3 + 20 iter，取**中位数**，并给 p10/p90；
- 吞吐：`tokens/iter ÷ ms_median`，单位 tok/s；
- 显存：`torch.cuda.max_memory_allocated()`，reset 后测峰值；
- 数值：bf16 路径统一对 **fp32 数学参考**比 max-abs-diff，kernel 级容差 2e-2；
- 训练一致性：同权重同数据前 3 步 loss 跨实现比对；
- 后端取证：`torch.profiler` 抓 kernel 名，按 flash / mem_efficient 归类断言。

## 局限

见 `results/REPORT.md` 第 7 节：硬件/软件栈不同、WAM 闭源、本机单 op launch 开销偏高，
以及 batch 上限这条声明的实测结论。所有未复现项都写明了原因，不改口径凑数。
