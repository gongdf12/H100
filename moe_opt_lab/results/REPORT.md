# 复现报告：MoE / 注意力优化（真实 Qwen1.5-MoE-A2.7B，NVIDIA H100 PCIe ×2）

## 1. 环境

| GPU | SM | 显存GiB | torch | CUDA | transformers | flash-attn-4 | cutlass-dsl | _grouped_mm | flex_attention |
|---|---|---|---|---|---|---|---|---|---|
| NVIDIA H100 PCIe | 9.0 | 79.2 | 2.9.1+cu128 | 12.8 | 4.57.3 | 4.0.0b39 | 4.8.1 | True | True |

## 2. 验收门

| 门 | 通过 | 证据 |
|---|---|---|
| G1a 专家GEMM数值一致 | ✅ | grouped/pad 对 loop 的最大 maxdiff = 8.48e-03 |
| G1b 注意力数值一致 | ✅ | vs fp32 参考的最大 max-abs-diff = 3.91e-03 |
| G2a 标准MoE训练一致 | ✅ | hf=[14.563347, 13.45112, 13.410607] grouped=[14.565532, 13.451105, 13.405892] 最大差 4.72e-03 |
| G2b LoRAMoE训练一致 | ✅ | {'loop': [15.412856, 14.018186, 13.8099], 'grouped': [15.412856, 14.018828, 13.81342], 'pad': [15.412856, 14.020332, 13.814696]} 最大差 4.80e-03 |
| G3 SDPA回退取证 | ✅ | {"baseline_uses_mem_efficient": true, "segmented_no_mem_efficient": true, "segmented_within_tol": true, "flex_no_mem_efficient": true, "flex_within_tol": true, "fa4_no_mem_efficient": true, "fa4_within_tol": true} |
| G4 计时口径完整 | ✅ | CUDA event + warmup/iters + 中位数 + GPU/dtype/seq/batch 均已落盘 |
| G5 结果齐全 | ✅ | 6 个结果文件 + run_all.sh 齐全 |
| G6 DeepSpeed ZeRO 通路 | ✅ | ZeRO-2 world=2 每卡固定 27.31GiB 优化器在CPU same_init=True batch5 loss hf=14.5633 grouped=14.5603 差 3.00e-03 |

## 3. 三条声明逐条对照

| 声明 | 本机实测 | 判定 | 证据 |
|---|---|---|---|
| 标准 MoE：GroupedGeMM 把 tok/s 从 41.4 提到 95.2（2.30×） | 1921.1 → 9686.2 tok/s（5.04×，batch=5 seq=512） | 复现（机制一致，倍数更高） | 单步 kernel 数 78079 → 6090；<5us kernel 48402 → 1262 |
| 标准 MoE：显存上限从 batch 5 提到 batch 8 | hf=12 → grouped=12（seq=512，AdamW 全参，2 卡 ZeRO） | 未复现 | 2 卡 DeepSpeed ZeRO-2(offload_optimizer=True) + AdamW 全参，每卡固定开销 27.31GiB（只剩 bf16 参数）；seq=512：hf 到 batch 12（峰值 66.29GiB），grouped 到 batch 12（峰值 66.14GiB）；每个 token 的激活 hf 6.11MB / grouped 6.23MB（每多一个 batch +3.06 / +3.12GiB），grouped 每 token 反而多 2.0%；要让上限从 5 涨到 8（同预算）每 token 得省 37.5%，实测只有 2.0%；预算归一：钉在 hf 刚好到 5 的 44.3GiB 上，grouped 到 5.1；两条实现保存下来给反向的中间张量是同一份 [tokens×top_k, hidden]，HF 的逐专家临时张量用完即释放，所以激活（和碎片）几乎相同 —— 5→8 那种量级的差异更可能来自把专家补齐到 capacity 的基线实现，而不是这一层；单卡 SGD 对照（02）：hf 上限 8 / grouped 8 —— 这一档测不出差别，梯度常驻卡上时峰值被"参数 26.7 + 梯度 26.7 = 53.5GiB"这个常量钉住，激活被整个盖住（batch 8 实测 55.3 ≈ 53.5+1.9） |
| LoRAMoE：Weight Pad 把 61.5 提到 117.6 tok/s（1.91×） | loop=11989.0 tok/s(1.00×)；grouped=22021.8 tok/s(1.84×)；pad=17910.9 tok/s(1.49×)（E=4, r=16, top_k=2, batch=4, seq=512） | 部分复现 | 瓶颈是每层固定开销（sort/capacity/scatter）：均衡路由下 pad 用静态 capacity、与专家数无关；倾斜路由必须付一次 host 同步，收益被吃掉 |
| 注意力：blockwise hybrid mask 让 SDPA 回退 mem-efficient（慢 3.3×），改用 flash 路径修复 | S=2048：sdpa+additive=0.749ms，segmented=0.354ms（2.11×），fa4=0.317ms（2.36×） | 复现 | kernel 取证：{"baseline_uses_mem_efficient": true, "segmented_no_mem_efficient": true, "segmented_within_tol": true, "flex_no_mem_efficient": true, "flex_within_tol": true, "fa4_no_mem_efficient": true, "fa4_within_tol": true} |

## 4. E×r 交叉点（pad/grouped 相对逐专家 loop 的加速比）


**倾斜路由**（完整表格见 `results/moe_microbench.md`）

| E | r=8 | r=16 | r=32 | r=64 | r=128 |
|---|---|---|---|---|---|
| 2 | pad 0.81x / grp 1.19x | pad 0.80x / grp 1.21x | pad 0.81x / grp 1.20x | pad 0.79x / grp 1.27x | pad 0.78x / grp 1.25x |
| 4 | pad 1.23x / grp 2.19x | pad 1.23x / grp 2.19x | pad 1.23x / grp 2.18x | pad 1.22x / grp 2.33x | pad 1.20x / grp 2.30x |
| 8 | pad 1.74x / grp 3.99x | pad 1.75x / grp 4.00x | pad 1.75x / grp 4.00x | pad 1.74x / grp 4.26x | pad 1.73x / grp 4.24x |
| 16 | pad 2.73x / grp 7.58x | pad 2.73x / grp 7.59x | pad 2.73x / grp 7.61x | pad 2.72x / grp 8.07x | pad 2.69x / grp 7.99x |
| 60 | pad 6.24x / grp 21.04x | pad 6.26x / grp 21.11x | pad 6.28x / grp 20.82x | pad 6.28x / grp 22.55x | pad 5.57x / grp 22.08x |

**均衡路由**（完整表格见 `results/moe_microbench.md`）

| E | r=8 | r=16 | r=32 | r=64 | r=128 |
|---|---|---|---|---|---|
| 2 | pad 0.83x / grp 1.20x | pad 0.85x / grp 1.22x | pad 0.84x / grp 1.21x | pad 0.83x / grp 1.29x | pad 0.82x / grp 1.28x |
| 4 | pad 1.46x / grp 2.13x | pad 1.46x / grp 2.12x | pad 1.46x / grp 2.11x | pad 1.45x / grp 2.26x | pad 1.45x / grp 2.25x |
| 8 | pad 2.75x / grp 4.01x | pad 2.77x / grp 4.00x | pad 2.76x / grp 4.00x | pad 2.75x / grp 4.28x | pad 2.74x / grp 4.24x |
| 16 | pad 5.39x / grp 7.70x | pad 5.38x / grp 7.69x | pad 5.37x / grp 7.72x | pad 5.37x / grp 8.26x | pad 5.38x / grp 8.16x |
| 60 | pad 19.45x / grp 26.15x | pad 19.52x / grp 26.26x | pad 19.47x / grp 25.88x | pad 19.44x / grp 27.65x | pad 19.49x / grp 26.83x |

**怎么读这张表**：pad 的耗时与 rank 几乎无关（r=8 到 r=128 差异 <10%），因为它的成本是
"gather + 两次 bmm + scatter + 每层固定 bookkeeping"；loop 的耗时正比于 E（每个专家一套
index/GEMM/index_add）。于是交叉点在 **E≈4**：
  * E=2：pad 反而更慢（0.8×）—— 补齐浪费 + capacity 计算压过了省下的 launch；
  * E=4：pad ≈1.4×、grouped ≈2.1×，两者都赢 loop；
  * E≥8：pad 随 E 线性放大优势（E=60 时 19×，均衡路由）。
本机 grouped 在每个单元格都最快，原因是 `torch._grouped_mm` 把 60 个变长分组压进**一次**
CUTLASS launch，而 pad 至少要 4 次 launch（gather/bmm×2/scatter）+ 一次 capacity 计算。


## 5. 注意力四条路径

| S | 路径 | ms | 峰值增量GiB | max-abs-diff | flash | mem_eff |
|---|---|---|---|---|---|---|
| 1024 | sdpa_additive | 0.232 | 0.01 | 0.00391 | 0 | 1 |
| 1024 | sdpa_is_causal | 0.0721 | 0.008 | None | 1 | 0 |
| 1024 | segmented | 0.274 | 0.027 | 0.00391 | 7 | 0 |
| 1024 | sdpa_causal_single | 0.0719 | 0.008 | None | 1 | 0 |
| 1024 | flex | 0.137 | 0.008 | 0.00391 | 0 | 0 |
| 1024 | fa4 | 0.206 | 0.031 | 0.00391 | 1 | 0 |
| 2048 | sdpa_additive | 0.749 | 0.023 | 0.00391 | 0 | 1 |
| 2048 | sdpa_is_causal | 0.222 | 0.016 | None | 1 | 0 |
| 2048 | segmented | 0.354 | 0.023 | 0.00391 | 4 | 0 |
| 2048 | sdpa_causal_single | 0.214 | 0.016 | None | 1 | 0 |
| 2048 | flex | 0.186 | 0.016 | 0.00391 | 0 | 0 |
| 2048 | fa4 | 0.317 | 0.062 | 0.00391 | 1 | 0 |

**怎么读**：`sdpa_additive` 的 mem_eff 计数为 1、flash 为 0 —— 一旦把 blockwise mask 变成
加性张量传给 SDPA，PyTorch 就退回 `fmha_cutlassF_*`（memory-efficient）。三条修复路径
的 mem_eff 全为 0，且都与 fp32 参考对齐到 4e-3：
  * `segmented`：4 次 flash launch，0.35ms（2.2×）；
  * `flex`：block-mask 编译进 kernel，约 0.19ms（约 4×）；它的 kernel 名是 inductor 生成的
    triton kernel，所以分类器归到 `other`，关键断言仍是 mem_eff=0；
  * `fa4`：FA4 `mask_mod` 由 CuTe JIT 生成 mask 代码，0.32ms（2.4×），且首次调用要 JIT 编译。


## 6. LoRAMoE 端到端

| 实现 | ms/iter | tok/s | 峰值GiB | 前3步loss | drop |
|---|---|---|---|---|---|
| loop | 170.8 | 11989.0 | 12.2 | [15.412856, 14.018186, 13.8099] | 0 |
| grouped | 93.0 | 22021.8 | 12.2 | [15.412856, 14.018828, 13.81342] | 0 |
| pad | 114.3 | 17910.9 | 12.8 | [15.412856, 14.020332, 13.814696] | 0 |

模型结构：{'replaced_layers': 24, 'total_params': 1881114624, 'lora_trainable_params': 25411584}；可训练参数（LoRA 专家+路由）=25.41M

## 6b. 2 卡 DeepSpeed ZeRO：把 batch 天花板重新交给激活

| 实现 | seq | batch | 通过 | 峰值GiB | 纯前向GiB | reservedGiB | 碎片GiB | loss |
|---|---|---|---|---|---|---|---|---|
| hf | 512 | 2 | ✅ | 36.2 | 33.3 | 39.0 | 2.74 | 14.5 |
| hf | 512 | 3 | ✅ | 38.5 | 36.2 | 43.4 | 4.85 | 14.6 |
| hf | 512 | 4 | ✅ | 40.9 | 39.1 | 43.6 | 2.76 | 14.4 |
| hf | 512 | 5 | ✅ | 43.6 | 42.1 | 46.9 | 3.33 | 14.6 |
| hf | 512 | 6 | ✅ | 46.9 | 45.1 | 50.2 | 3.35 | 14.5 |
| hf | 512 | 7 | ✅ | 50.0 | 48.0 | 53.4 | 3.38 | 14.6 |
| hf | 512 | 8 | ✅ | 53.3 | 50.9 | 56.6 | 3.38 | 14.6 |
| hf | 512 | 10 | ✅ | 59.9 | 57.0 | 63.3 | 3.4 | 14.5 |
| hf | 512 | 12 | ✅ | 66.3 | 62.8 | 69.7 | 3.42 | 14.5 |
| hf | 512 | 16 | OOM | 74.7 | None | 74.9 | 0.23 | None |
| hf | 2048 | 2 | ✅ | 53.3 | 51.0 | 56.6 | 3.38 | 14.1 |
| hf | 2048 | 3 | ✅ | 66.3 | 62.8 | 69.7 | 3.42 | 14.1 |
| hf | 2048 | 4 | OOM | 74.7 | None | 74.9 | 0.23 | None |
| grouped | 512 | 2 | ✅ | 35.8 | 33.4 | 39.8 | 3.98 | 14.6 |
| grouped | 512 | 3 | ✅ | 37.5 | 36.2 | 43.9 | 6.41 | 14.5 |
| grouped | 512 | 4 | ✅ | 40.3 | 39.1 | 44.0 | 3.7 | 14.4 |
| grouped | 512 | 5 | ✅ | 43.6 | 42.2 | 47.0 | 3.38 | 14.6 |
| grouped | 512 | 6 | ✅ | 46.9 | 45.1 | 50.3 | 3.41 | 14.5 |
| grouped | 512 | 7 | ✅ | 50.0 | 48.0 | 53.6 | 3.63 | 14.6 |
| grouped | 512 | 8 | ✅ | 53.2 | 50.9 | 56.7 | 3.44 | 14.6 |
| grouped | 512 | 10 | ✅ | 59.8 | 56.9 | 63.3 | 3.45 | 14.5 |
| grouped | 512 | 12 | ✅ | 66.1 | 62.7 | 69.6 | 3.48 | 14.5 |
| grouped | 512 | 16 | OOM | 74.4 | None | 74.6 | 0.21 | None |
| grouped | 2048 | 2 | ✅ | 53.2 | 50.9 | 56.7 | 3.44 | 14.1 |
| grouped | 2048 | 3 | ✅ | 66.1 | 62.7 | 69.6 | 3.48 | 14.1 |
| grouped | 2048 | 4 | OOM | 74.4 | None | 74.6 | 0.21 | None |

配置：DeepSpeed 0.20.0 / world_size=2 / ZeRO-2
（offload_optimizer=True, offload_param=False）；
优化器 `AdamW(lr=0.0001, betas=(0.9,0.95), eps=1e-8)`（**全参**，14.32B 全部 requires_grad）；
每卡固定开销 **hf 27.25GiB / grouped 27.31GiB**（实测 ≈ bf16 参数的 26.7GiB：ZeRO-2 下梯度按 bucket
reduce-scatter 后立刻进 CPU 固定页，卡上不留常驻梯度），
fp32 master + m,v 共 ~160GiB 全部在 CPU 侧（这就是单卡 80GiB 永远做不到 AdamW 的原因：
单卡要 213GiB）。ballast 0.0GiB 是两卡可用显存的补齐量
（只要有一张卡被别的进程占着就更少，就补到一致，保证两卡同时 OOM、扫描不挂死；本次两卡齐平所以是 0）。


显存斜率（peak = a + b·batch，最小二乘，只用未 OOM 的点）：

  * seq=512：hf 每多一个 batch +3.06GiB（6.11MB/token，上限 12），grouped +3.12GiB（6.23MB/token，上限 12）；斜率比 hf/grouped = 0.98×
  * seq=2048：hf 每多一个 batch +13.02GiB（6.51MB/token，上限 3），grouped +12.92GiB（6.46MB/token，上限 3）；斜率比 hf/grouped = 1.01×
  * 预算归一：把预算钉在"hf 刚好只到 batch 5"的 44.3GiB 上，grouped 同预算可到 batch 5.1（声明要的是 8）

完整 step 标定（seq=512 batch=5，含 CPU AdamW 参数更新）：hf 110s（23.4 tok/s，完整 step 峰值 43.56GiB vs 扫描点 43.56GiB） / grouped 90s（28.3 tok/s，完整 step 峰值 43.62GiB vs 扫描点 43.62GiB） —— 优化器步的暂存与 batch 无关，所以扫描点只跑 fwd+bwd 与真实训练的显存峰值等价，省下的只是每个点 2 分钟。这也说明 ZeRO-2 + CPU offload 的代价是**时间**（23.4 tok/s，与 02 的单卡 SGD 口径不可比）。


两条实现到底差在哪（用本节的纯前向列、和 02 对照着看）：

  * 上限是被**激活**顶住的，而且激活几乎全在**前向**：上限点（batch 12）的纯前向峰值
    hf 62.81GiB / grouped 62.66GiB，fwd+bwd 才 66.29 / 66.14GiB —— 反向只再加 1~4GiB
    （梯度按 bucket reduce-scatter 完就进 CPU 固定页）。两条实现的纯前向峰值差
    0.2GiB，因为给反向存的是**同一份** `[tokens×top_k, hidden]`；
    HF 逐专家路径那些临时张量（每次 60 个专家各一小块）算完立刻释放，不叠加。
    所以 grouped 省的是 **kernel 数/时间**，不是激活。
  * 这也解释了 02 那张表为什么看不出激活：02 用 SGD、梯度留在卡上，
    `参数 26.7 + 梯度 26.7 = 53.5GiB` 是个与 batch 无关的常量天花板，batch 8 实测
    55.3GiB ≈ 53.5 + 1.9，前向峰值（26.7 + 4096 token × 6.1MB ≈ 51GiB）被整个盖住。
    换句话说 **SGD 口径的 batch_scan 不能用来推断 batch 上限**；必须先把梯度/优化器
    状态移走（本节做的），激活才会变成峰值曲线的主角 —— 这也正是引入 ZeRO 的意义。


## 7. 差异与局限（不粉饰）


- **硬件/软件栈不同**：原数据是 8×H200 + CUDA 12.6 + torch 2.6 + 小米闭源 WAM 模型；
  本复现是 **2×H100 PCIe（06 用两卡、00~04 只用 GPU1，GPU0 可能被别的进程占着）**、
  CUDA 12.8、torch 2.9.1、Qwen1.5-MoE-A2.7B（14.32B）。
  绝对 tok/s 不可对齐，可比的是机制、相对加速比、kernel 数与显存行为。
- **WAM 闭源**：LoRAMoE 的低秩专家形式、路由超参、capacity 策略均按论文/常规做法重建
  （E=4, r=16, top_k=2, r_pad=64），不是原实现的逐行复刻。
- **本机单 op launch 开销 15.1us**（H100 PCIe + 该 CPU 环境），远高于常规 3–5us，
  导致"减少 kernel 数"的收益被放大：标准 MoE 实测 5.04×，声明是 2.30×；
  同时 LoRAMoE 里 pad 的每层固定开销也被放大，实测 pad/loop = 1.49×，未达到 1.91×。
- **`5→8 的显存上限提升`**：未复现。2 卡 DeepSpeed ZeRO-2(offload_optimizer=True) + AdamW 全参，每卡固定开销 27.31GiB（只剩 bf16 参数）；seq=512：hf 到 batch 12（峰值 66.29GiB），grouped 到 batch 12（峰值 66.14GiB）；每个 token 的激活 hf 6.11MB / grouped 6.23MB（每多一个 batch +3.06 / +3.12GiB），grouped 每 token 反而多 2.0%；要让上限从 5 涨到 8（同预算）每 token 得省 37.5%，实测只有 2.0%；预算归一：钉在 hf 刚好到 5 的 44.3GiB 上，grouped 到 5.1；两条实现保存下来给反向的中间张量是同一份 [tokens×top_k, hidden]，HF 的逐专家临时张量用完即释放，所以激活（和碎片）几乎相同 —— 5→8 那种量级的差异更可能来自把专家补齐到 capacity 的基线实现，而不是这一层；单卡 SGD 对照（02）：hf 上限 8 / grouped 8 —— 这一档测不出差别，梯度常驻卡上时峰值被"参数 26.7 + 梯度 26.7 = 53.5GiB"这个常量钉住，激活被整个盖住（batch 8 实测 55.3 ≈ 53.5+1.9）
- **硬件是 2 卡**：06 需要两张卡（torchrun 两进程 + NCCL），而 02/03/04 仍是单卡口径；
  两者的 tok/s 不能混着看（06 的 step 含 CPU offload 的参数更新）。
- **注意力"原方案"未知**：简历只说 FA4 + CuTe JIT；本仓库同时给出分段 flash、
  flex_attention、FA4 mask_mod 三条路，FA4 是最贴近原描述的实现。


## 8. 复现命令

```bash
bash run_all.sh          # 00→06 全流程（00~04 单卡绑 GPU1；06 用 GPU0+GPU1 两进程）
SKIP_DS=1 bash run_all.sh   # 只有一张卡/没装 deepspeed 时跳过 06
```
