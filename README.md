# H100

单机 **NVIDIA H100 PCIe 80GB（SM90）** 上的多项目工作快照：把 `/home/gdf` 下几个项目的
**主要代码 + 关键小数据/结果文件** 汇总到一个仓库，模型权重、trace、ONNX、数据集大文件等
体积敏感内容全部剔除（清单见 [§3](#3-未纳入仓库的内容及原因)）。

环境基线：torch 2.9.1+cu128 / CUDA 12.8 / Python 3.13 / Ubuntu 22.04，
部分实验用到 `flash-attn-4 4.0.0b39`、DeepSpeed ZeRO、ONNX Runtime、Android NDK。

## 1. 目录总览

| 目录 | 是什么 | 体积 | 文件数 |
|---|---|---|---|
| [`prune_sd3/`](prune_sd3) | SD3-Medium 结构化/非结构化**剪枝**主项目：OBS-Diff 复现 + 基于 OBS/RL 的结构化剪枝 + SD3-Large/SDXL 代码分支 + GCC3/本地数据集小样 | 11M | — |
| [`ppo_distill/`](ppo_distill) | **DMD2**（Distribution Matching Distillation）训练框架 + PPO/a3c 训练日志 + wandb run 记录 | 8.9M | — |
| [`sd3_edge_mobile/`](sd3_edge_mobile) | SD3-medium(pruned 0.45) → **INT4 端侧部署工具链**：导出/量化/数值验收脚本 + Android(Kotlin) 工程源码 | 3.7M | — |
| [`qwen_moe_trace/`](qwen_moe_trace) | **proftrace**：PyTorch Profiler Chrome trace 调用链还原工具（Qwen1.5-MoE 真机 trace 归因） | 1.8M | — |
| [`moe_opt_lab/`](moe_opt_lab) | **MoE / 注意力优化真机复现**：GroupedGeMM、LoRAMoE Weight Pad、blockwise hybrid mask + 全部 results | 456K | — |
| [`asyncddp-main/`](asyncddp-main) | **Asyncddp**（基于 BlueFog 的去中心化异步训练框架）源码 | 5.4M | — |
| [`eval_output/`](eval_output) | 各剪枝方法（OBS-Diff / Wanda / Diff-Pruning / RL）在 SD3、SDXL 上的**生成效果对比图**（12 张 PNG） | 17M | 12 |
| [`out_model/`](out_model) | 剪枝 checkpoint 的元信息（3.4GB 权重本身未上传，且已于 2026-12-03 从本机删除，见该目录 README） | 4K | 1 |

合计约 **45MB / 695 个文件**，最大的单个文件 2.6MB（GCC3 validation 子集）。

## 2. 各项目要点

### 2.1 `prune_sd3/` —— SD3-Medium 剪枝

```
totol_code/          RL/OBS 结构化剪枝主入口（main.py, rl_agent_structured.py, lib/, scripts/）
  data/              prune_num0..3.json、rl_budget_example.json 等剪枝预算配置
  sd3_medium_json_data/  SD3-medium 逐层重要性/OBS 统计（prune_num0..N.json，每份 244K）
OBS-Diff-main/       OBS-Diff 官方实现（非结构化剪枝基线，figures/ 已剔除）
RL_obs/              RL + OBS 的结构化剪枝变体（data/ 校准激活 2.8G 已剔除）
total_code_large/    SD3-**Large** 分支代码（`lib/dist_rl_sd3large.py`、`prune.py`、`rl.py` 等 7 个文件与 totol_code 不同）
total_model_sdxl/    **SDXL** 分支代码（`lib/dist_rl_sdxl.py`、`dataloader.py` 等 8 个文件与 totol_code 不同）
GCC3/                fruit.csv + Validation_GCC-1.1.0-Validation.tsv（2.6M，训练集 1.08G 未上传）
local_dataset/       dataset_dict.json（COCO 采样字典；图像 7G 未上传）
setup.py / requirements.txt
```

### 2.2 `ppo_distill/` —— DMD2 蒸馏

`test.py` 是 SDXL DMD2 4-step 推理的最小复现脚本；`DMD2/` 是完整训练框架
（`main/train_sd.py`、`main/sd_guidance.py`、`main/edm`、`dnnlib`、`torch_utils`、
`experiments/`、`fsdp_configs/`、`docs/`）。`train_old.log` / `train_new_a3c.log`
是训练过程的完整日志（155MB 的 `train_change.log` 与 `wandb/`、`data_model_train/` 未上传），
`wandb_runs/` 保留 `/home/gdf/wandb/wandb` 下 7 个 run 的日志（2025-12-21 ~ 12-28 的 PPO/a3c 训练）。

### 2.3 `sd3_edge_mobile/` —— INT4 端侧部署

链路上游是 `prune_sd3` 产出的 `pruned_model_0.45.pt`（1.438B 参数 / fp16）：

```
01 载入探测 → 02 FFN 零填充 3379→3392 → 03 transformer ONNX → 06 INT4(MatMulNBits, b64, RTN)
→ 07 数值验收（逐模型 rel_l2 + 端到端 PSNR 55.5dB）→ 09 assets → 11 APK
```

仓库内保留 `src/sd3_edge/`（可复用库）、`scripts/01..11`、`configs/export_sd3_pruned.json`、
Android 工程源码（`android/app/src`，`app/build` 与 APK 已剔除）以及验收产物
`out/02_padded`、`out/07_parity`、`out/08_bench`（json + 对比图，约 3.8M）。

### 2.4 `qwen_moe_trace/` —— proftrace

把 `Python function → CPU op → CUDA launch → GPU kernel` 拼成调用链并按帧聚合，
处理 autograd 跨迭代错挂、MoE 小算子风暴等真实场景。仓库保留 `src/`、`tests/`、
`scripts/00~02`、`docs/VERIFICATION.md`、`out/reports`、`out/report.md` 与各验收日志；
`out/synth`(4.8G)、`out/traces`(3.4G) 原始 trace 未上传。

### 2.5 `moe_opt_lab/` —— MoE/注意力优化复现

`moeopt/` 内含 `models/qwen_moe_grouped.py`（GroupedGeMM 替换 HF 逐专家 180 个小 GEMM）、
`kernels/weight_pad.py`（LoRAMoE 权重堆叠 + rank 补零 + 单次 bmm）、`attn/`（分段 flash /
flex_attention / FA4 `mask_mod`）。`results/` 保留全部 json/log 与 `REPORT.md`（8/8 验收门）。

### 2.6 `asyncddp-main/` —— Asyncddp

BlueFog 去中心化异步训练包源码（`bluefog/{torch,common,run,tensorflow}`、`test/`、
`examples/`、`docs/`、dockerfile、Makefile）。已剔除编译产物 `build/`、`dist/`、`tmp/`、
`resources/`、`bluefog/MNIST/`（64M）与 `.so` / `.o` 二进制。

### 2.7 与 `gongdf12` 账号下其他仓库的对应关系

同一台机器上的工作还分散在另外几个仓库里，避免重复上传：

| 本机路径 | 已存在的 GitHub 仓库 | 说明 |
|---|---|---|
| `prune_sd3/total_code_large/`、`total_model_sdxl/` | 本仓库 `prune_sd3/` | 之前只把 prune_num json 数据（`sd3medium/`、`sdlarge/`、`sdxl_cat/`、`sdxl_fruit/`）和 `RL_obs_var/` 放在了 [`task_aware_diff_pruning`](https://github.com/gongdf12/task_aware_diff_pruning)，两份分支代码本次补齐到本仓库 |
| `prune_sd3`（论文代码 + eval 脚本） | [`task_aware_diff_pruning`](https://github.com/gongdf12/task_aware_diff_pruning)（public） | 含 `RL_obs_var/lib` 全量（concept/diff_pruning/wanda 等）与 `eval/` 脚本 |
| `ppo_distill/DMD2` | [`ppo_DMD2`](https://github.com/gongdf12/ppo_DMD2)（private） | 上游 fork + wandb 媒体文件；本仓库保留精简版与日志 |
| `asyncddp-main` | [`asyncddp`](https://github.com/gongdf12/asyncddp)（public） | 该仓库含 `bluefog/MNIST` 数据与 `resources/` PDF，本仓库只留源码 |

## 3. 未纳入仓库的内容及原因

| 原路径 | 体积 | 原因 |
|---|---|---|
| `prune_sd3/sd3-medium-diffusers/` | 29G | SD3-medium 原始 diffusers 权重 |
| `prune_sd3/local_dataset/{train,test2017}` | 7.0G | COCO 采样子集图像（仅保留 `dataset_dict.json`） |
| `prune_sd3/RL_obs/data/` | 2.8G | RL 训练最优模型 `best_3_model.pt`（已于 12-03 删除）+ 校准激活 |
| `prune_sd3/GCC3/Train_GCC-training*.tsv` | 1.08G | GCC3M 训练集（仅保留 Validation 子集 + fruit.csv） |
| `prune_sd3/eval/` | 213M | 213 张全量评测图（代表性对比图见 `eval_output/`） |
| `prune_sd3/OBS-Diff-main/figures/` | 8.9M | 论文配图 |
| `ppo_distill/DMD2/data_model_train/` | 51G | 训练数据（ImageNet lmdb 20G + 其 zip 13G 仍在）；其中权重/checkpoint `.bin`、`edm-*.pkl` 已于 12-03 删除 |
| `ppo_distill/DMD2/wandb/` | 1.1G | wandb 运行记录 |
| `ppo_distill/DMD2/train_change.log` | 155M | 超长训练日志（小日志已保留） |
| `ppo_distill/DMD2/.git/` | 4.7M | 上游 DMD2 仓库历史 |
| `sd3_edge_mobile/out/{01_fp32_reference,03_transformer_onnx,04_vae_onnx,05_text_onnx,06_int4,09_android_assets,11_apk}` | ~35G | ONNX / INT4 权重 / APK 二进制 |
| `sd3_edge_mobile/android/app/build/` | 189M | Gradle 编译产物（含 .so、apk） |
| `qwen_moe_trace/out/{synth,traces}` | 8.2G | 原始 profiler trace |
| `out_model/diff_pruning_sd3medium_20.pth` | 3.4G | 剪枝权重，见 [`out_model/README.md`](out_model/README.md)（含 md5） |
| `toolchains/`、`Android/Sdk/` | 920M + 458M | 第三方 JDK / Gradle / Android SDK |
| `moe_opt_lab/.venv/`、`*.whl`；各项目 `__pycache__/`、`.pytest_cache/`、`*.egg-info/` | — | 环境与构建缓存 |
| `asyncddp-main/{build,dist,tmp,resources}`、`bluefog/MNIST/`、`*.so`、`*.o` | ~80M | 编译产物 / 示例数据 |

需要其中任何一项时按原路径回本机取，或从上游公开地址重新下载
（SD3-medium：`stabilityai/stable-diffusion-3-medium-diffusers`；
DMD2：`tianweiy/DMD2`；OBS-Diff：<https://arxiv.org/abs/2510.06751>；
BLIP/COCO 采样说明见 `prune_sd3/totol_code/data/gcc3m_preprocessing.py`）。

> 注意：表中的**权重类**文件（`sd3-medium-diffusers/`、`RL_obs/data/best_3_model.pt`、
> `data_model_train/**/*.bin|pkl`、`out_model/*.pth`）已在 2026-12-03 的磁盘清理中
> **从本机删除**，详见 [§3.1](#31-2026-12-03-磁盘清理已删除的-100mb-权重checkpoint)。
> 数据集、ONNX 导出、trace 等非权重大文件仍在原路径。

### 3.1 2026-12-03 磁盘清理：已删除的 >100MB 权重/checkpoint

按要求把本机所有 >100MB 的**权重/checkpoint** 文件删除（只留代码、ONNX 导出、数据集与 trace），
共 **40 个文件 / 72.46 GiB**，`/` 可用空间 181G → 253G。逐条记录（字节数 + 绝对路径）见
[`DELETED_WEIGHTS_2026-12-03.txt`](DELETED_WEIGHTS_2026-12-03.txt)。

| 分组 | 文件数 | 体积 | 内容 | 恢复方式 |
|---|---|---|---|---|
| `prune_sd3/sd3-medium-diffusers/**/*.safetensors` | 12 | 28.87 GiB | SD3-medium 原始权重（fp16 + fp32 两份） | 重新 `huggingface-cli download stabilityai/stable-diffusion-3-medium-diffusers` |
| `.cache/modelscope/hub/**`（SDXL unet/TE、CLIP、bert、ImageReward 等） | 15 | 17.58 GiB | modelscope / HF 本地缓存 | 重新下载即可 |
| `ppo_distill/DMD2/data_model_train/data/point_model/*.bin` | 4 | 7.93 GiB | EDM 教师/学生 checkpoint + optimizer（**自己产出**） | 需重训，或从 `tianweiy/DMD2` 取发布权重 |
| `.../checkpoint_model_217500/*.bin` | 4 | 7.93 GiB | DMD2 第 217500 步训练 checkpoint + optimizer（**自己产出**） | 重训（训练数据 `data_model_train/data` 仍在） |
| `out_model/diff_pruning_sd3medium_20.pth` | 1 | 3.39 GiB | **20% 差分剪枝权重，无副本** | 用 `prune_sd3/` 重新剪枝（md5 `6cc469a31e131153bf8a99bfd6855645`） |
| `sd3_edge_mobile/out/01_fp32_reference/transformer_weights.safetensors` | 1 | 2.78 GiB | 端侧链路的 fp32 参考权重（**自己导出**） | 由剪枝权重重新导出（`scripts/01_load_inspect.py`） |
| `prune_sd3/RL_obs/data/best_3_model.pt` | 1 | 2.78 GiB | **RL 结构化剪枝最优模型，无副本** | 重跑 `RL_obs` 训练 |
| `ppo_distill/DMD2/data_model_train/data/edm-imagenet-64x64-cond-adm.pkl` | 1 | 1.10 GiB | EDM ImageNet-64 条件模型（**自己产出/转换**） | 上游 EDM 发布包 |
| `.cache/torch/hub/checkpoints/inception_v3_google-*.pth` | 1 | 0.10 GiB | FID 用的 Inception 权重 | torchvision 自动重新下载 |

其中 **约 25.9G 是本机训练/剪枝产出、GitHub 上没有副本**（`out_model/*.pth`、
`RL_obs/data/best_3_model.pt`、两个 EDM/DMD2 checkpoint、`01_fp32_reference`），
其余均为可从上游重新下载的权重或缓存。

## 4. 使用

```bash
git clone https://github.com/gongdf12/H100.git && cd H100

# 剪枝（以 SD3-medium 结构化剪枝为例）
cd prune_sd3 && pip install -r requirements.txt
bash totol_code/scripts/OBS_Diff_Structured.sh

# 端侧导出 + 数值验收（或分步跑 01..11，见 scripts/run_all.sh）
cd ../sd3_edge_mobile && bash scripts/run_all.sh

# MoE 优化复现
cd ../moe_opt_lab && bash run_all.sh

# trace 归因
cd ../qwen_moe_trace && python scripts/01_capture_trace.py --help
```

各目录内的 `README.md` / `REPORT.md` / `docs/` 是该子项目的原始文档，数字口径以它们为准。

## 5. 说明

* 本仓库是**工作快照**，不是可独立运行的发行版：多数脚本依赖本机绝对路径
  （如 `/home/gdf/prune_sd3/...`、`/home/gdf/sd3_edge_mobile/out/...`）与未上传的大权重。
* 大文件与二进制通过 `.gitignore` 兜底，避免后续误提交。
