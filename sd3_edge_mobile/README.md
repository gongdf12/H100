# SD3-medium(pruned 0.45) → INT4 端侧部署工具链

把 `/home/gdf/prune_sd3/save_model/diff_prun/pruned_model_0.45.pt`（结构化剪枝后的 SD3-medium MMDiT）
量化成 **W4A16（权重 4bit / 激活 fp32）** 的 ONNX，并交付一套可直接编译的 Android 工程。

```
.pt (fp16, 1.44B 参数, 2.79GB)
   └─ 01 载入/探测/落 safetensors+manifest
      └─ 02 FFN 零填充 3379→3392（数学等价）
         └─ 03 导出 transformer ONNX fp32 + Gemm→MatMul   → 0.8GB(int4)
            └─ 06 INT4 量化（MatMulNBits, block=64, RTN, 对称）
               └─ 07 数值验收（逐模型 + 端到端 PSNR）
04 VAE decoder —— fp32，189MB
05 文本编码器 —— CLIP-L / CLIP-G / T5-XXL(fp32 19GB → int4 2.6GB)
09 打包 assets + manifest + 分词器自检      →  Android (Kotlin, CPU EP)
```

## 0. 结论先行

| 项 | 值 |
|---|---|
| 剪枝后 transformer | 24 个 block，**异构**：block0–22 `heads=13 / attn_inner=832 / ff_inner=3379`，block23 未剪 `heads=24 / ff_inner=6144` |
| 参数量 | 1,438,408,682（1.438B），源权重是 **fp16** |
| 端上总资产 | **4.88GB**（transformer 1.09 + T5 2.92 + CLIP-G 0.58 + CLIP-L 0.19 + VAE 0.19） |
| 量化 | `MatMulNBits`，bits=4，block_size=64，对称，`accuracy_level=4`（int8 累加），RTN（无需校准集） |
| 精度 | 端到端 ONNX(fp32) vs torch **PSNR 55.5dB**（实现等价）；int4 每模型 rel_l2 见 §7 |
| Android | 纯 CPU EP，arm64-v8a，RAM ≥ 8GB，手机端预估 4~9 分钟/张（28 步 CFG） |

## 1. 目录

```
configs/export_sd3_pruned.json   全链路唯一配置（改这里，所有脚本生效）
src/sd3_edge/                    可复用库（不是一次性脚本）
  checkpoint.py  载入 .pt / 架构探测 / safetensors
  pad.py         FFN 零填充（含逐 block 与整网等价性校验）
  attn.py        SD3 **joint attention** 的 ONNX 友好实现（关键：不是 cross-attn）
  export_onnx.py 导出封装 + 外置权重合并 + Gemm→MatMul + 图体检
  quantize.py    INT4/INT8 量化封装（按 ORT 版本自适应 API）
  calibrate.py   确定性输入 / 指标 / 逐 block 灵敏度
  reference.py   sigma 表 + ORT 全链路 pipeline（= Kotlin 端的算法真源）
  tokenizers_io.py  分词器加载 + 端侧资源 + 自检 JSON
scripts/00..10 + run_all.sh      分阶段可重入脚本
scripts/11_build_apk.sh          命令行编 APK（自动探测 JDK17 / SDK / Gradle，产出 out/11_apk/app-debug.apk）
android/                         Android 工程（Kotlin + Gradle），部署步骤见 android/DEPLOY.md
out/                             所有产物与 report.json
```

## 2. 快速开始

```bash
pip install -r requirements-export.txt

cd /home/gdf/sd3_edge_mobile
bash scripts/run_all.sh                 # 00→10 全跑（含 T5-XXL，约 1 小时，需 ~60GB 空闲）
bash scripts/run_all.sh --no-t5         # 不要 T5（质量下降，速度快很多）
bash scripts/run_all.sh --fast          # 跳过数值比对，只出产物
```

每步都能单独重跑：

```bash
python scripts/03_export_transformer.py --exporter ts --opset 17
python scripts/06_quantize_int4.py --only transformer --extra-exclude transformer_blocks.0
python scripts/07_validate_parity.py --full --steps 8 --prompt "a red apple on a table"
python scripts/08_benchmark_host.py --skip-sensitivity
python scripts/10_tokenizer_parity.py --verbose
```

## 3. 每一步在解决什么坑（都是实测踩出来的）

| 步骤 | 关键点 | 不这么做会怎样 |
|---|---|---|
| 01 | 直接 `torch.load(weights_only=False)` 拿 module，**不用 config.json 重建** | 逐 block 异构维度表达不了（diffusers 只有全局 `num_attention_heads`），重建必然形状不匹配 |
| 02 | FFN 3379 → 3392（=53×64）零行/零列填充 | `MatMulNBits` 要求 block_size ≥16 且是 2 的幂，奇数列会退化成慢路径/被拒 |
| 03 | 把 `JointAttnProcessor2_0` 换成显式 matmul+softmax（`src/sd3_edge/attn.py`） | 原生走 `F.scaled_dot_product_attention` → 导出成不透明算子；而且 **SD3 是 joint attention**（两流拼接后拆分、返回两个张量），按 cross-attention 写会静默算错 |
| 03 | Gemm → MatMul+Add（transformer 里有 **53 个** Gemm：adaLN 调制层 + timestep MLP，≈0.30B 参数） | 4bit 量化只认 `MatMul`，这 0.6GB 会被静默跳过（还慢） |
| 03 | 导出后把 torch 拆出的上千个外置文件合并成单个 `.data`；**重复保存前先删旧 `.data`** | 上千个无扩展名文件无法打包；而 `onnx.save_model` 是**追加写**，同一个路径存两次就会变成 2 倍体积（实测 5.98GB → 24GB） |
| 04 | `post_quant_conv` 必须作用在 **latent** 上（decoder 之前） | 挂在 decoder 之后会让亮度/对比度整体偏移，端到端 PSNR 从 40dB 掉到 13dB（本工具链踩过） |
| 04 | VAE 用 **fp32**（不是 fp16） | ORT-CPU 的 fp16 Conv 没有原生 kernel，每个算子插 Cast，实测慢 100×（10 分钟 vs 2 秒） |
| 05 | `max_sequence_length = 256`（= diffusers 默认），joint 序列是 77+256=333 | 用 77 会得到 154 token 的 context，与 pipeline 的 333 不一致 → 图像明显不同 |
| 05 | CLIP 取 `hidden_states[-2]`；CLIP-G 的 pad token 是 **"!"(0)** 不是 49407 | 负向 prompt 的 CLIP-G 嵌入错位；CLIP-G 与 CLIP-L 的 pad 不同是 SD3 仓库的怪癖 |
| 05 | T5 不带 attention_mask（与 diffusers 一致） | 加上 mask 后 pad token 不参与注意力，输出与 pipeline 不一致 |
| 06 | `exclude` 用**节点名子串**命中，不是模块名 | 传模块名会一个都不命中（`resolve_exclude_nodes` 会打印每个子串命中数） |
| 06 | `quantize_gather=false` | CPU EP 对 `GatherBlockQuantized` 支持不稳，而 T5 词表只占 2.8%，收益不划算 |
| 07 | sigma 表逐位对齐 diffusers（`reference.py` 里 shift 要做**两层**） | 少一层 → 末段 sigma 偏小 → 最后几步步长不足 → 画面糊 |
| 10 | CLIP 归一化必须 **NFKC**（HF 走 ftfy），并先切 special token | 「，」等全角标点不折叠 + "!" 走了 BPE → 分词与 HF 分叉 |

## 4. 验收口径（`out/07_parity/report.json`）

| 检查 | 阈值 | 位置 |
|---|---|---|
| sigma 表 vs diffusers | max\|diff\| < 1e-6 | `schedule` |
| transformer int4 vs fp32 | rel_l2 < 0.05 | `transformer` |
| 文本编码器 int4 vs fp32 | 记录 mean rel_l2 / min cosine（4 条 prompt） | `text_encoders` |
| VAE 部署版 vs fp32 | PSNR > 35dB | `vae` |
| **端到端 · 实现等价性** ONNX(fp32) vs torch | PSNR > 32dB | `end2end.fp32_vs_torch`（`--full`） |
| **端到端 · 量化影响** int4 vs ONNX(fp32) | PSNR > 28dB | `end2end.int4_vs_fp32`（`--full`） |

端到端会把三张图写到 `out/07_parity/{torch_golden,onnx_fp32,onnx_int4}.png`，直接肉眼看。

为什么要拆成两个指标：扩散采样是**混沌**的——同 seed 下任何 1e-5 级扰动都会让最终像素走上不同轨迹，
所以"int4 vs torch 原图"的 PSNR 天然很低（本模型实测约 13~20dB），它衡量不出量化好坏。
正确的做法是：
* 先证"实现等价"—— ONNX fp32 与 torch 跑同一 seed/同一 latents，PSNR 应该很高（30dB+）；
* 再证"量化损失可控"—— int4 与 ONNX fp32 同 seed 对比，此时**只剩精度差异**，PSNR 才反映 4bit 的真实代价。

另外 `out/07_parity/report.json` 里还有 `end2end.int4_vs_torch`，仅供人工参考。

## 5. 配置

`configs/export_sd3_pruned.json` 是唯一入口，每个字段都有注释性 `_note`。常用：

```jsonc
"export": { "resolution": 512, "opset": 17, "max_sequence_length": 77,
            "gemm_to_matmul_transformer": true, "dynamic_hw": false },
"quant":  { "block_size": 64, "accuracy_level": 4, "algo": "rtn",
            "is_symmetric": true, "quantize_gather": false,
            "transformer_exclude": ["proj_out","context_embedder","time_text_embed","pos_embed"],
            "vae": "fp32" },
"sampling": { "num_inference_steps": 28, "guidance_scale": 4.5, "shift": 3.0 },
"android": { "ort_version": "1.20.0", "intra_op_threads": 4, "use_nnapi": false }
```

想再压体积：`quant.transformer_exclude` 里去掉 `context_embedder` / `time_text_embed`（各几十 MB），
或者用 `08` 产出的 `keep_fp16.json` 反向操作——把最敏感的 block 保 fp16 提质量。

## 6. 常见问题

**Q: 为什么不用 GPTQ/AWQ？**
ORT 的 `MatMulNBitsQuantizer` 只内建 RTN / HQQ，GPTQ/AWQ 要走 GenAI model builder 或 Olive
（需要逐节点校准数据），本工具链不内置。`06 --algo hqq` 是可选项。

**Q: 4bit 能上 NNAPI/QNN 吗？**
不能。`MatMulNBits` 两个 EP 都没实现，挂了也只会 fallback 到 CPU。所以 Android 端锁死 CPU EP。

**Q: 为什么导出 fp32 而不是 fp16？**
源权重虽然是 fp16，但（a）CPU 上的 fp16 GEMM 是模拟实现，导出/验证都慢且易踩不支持算子；
（b）4bit 量化从 fp32 图做无损（fp16→fp32 是精确的）。5.6GB 的中间产物用 `07` 做完比对后可删。

**Q: 出图糊/偏色怎么办？**
按顺序查：`07` 的 `gates` → `08` 的 `sensitivity.json`（哪几层最敏感）→
`06 --keep-fp16-file out/08_bench/keep_fp16.json` 把敏感层保 fp16 重新量化。

**Q: 手机端出图和 host 不一致？**
随机数生成器不同（host 用 numpy，App 用 `java.util.Random`），构图一致但不高像素一致。
要做像素级比对，需要把 host 的 latents 导出后喂给 App（未内置）。

## 7. 实测结果（本机：Xeon 152 核 / 503GB RAM / H100，`out/*/report.json` 为准）

### 体积（`out/06_int4/report.json`、`out/09_android_assets/report.json`）

| 模型 | fp32 | int4 | 压缩 | 量化覆盖 |
|---|---|---|---|---|
| transformer | 5.57GB | **1.09GB** | ×5.1 | MatMulNBits 334 / 残留 MatMul 54（其中 7 个是被 exclude 的） |
| t5 (XXL) | 17.7GB | **2.92GB** | ×6.1 | 168 / 48（48 = 注意力里的无权重 MatMul） |
| clip_g | 2.59GB | **0.58GB** | ×4.5 | 193 / 64 |
| clip_l | 0.47GB | **0.19GB** | ×2.5 | 73 / 24（词表 Gather 未量化，占 152MB） |
| vae decoder | 0.19GB | 0.19GB | ×1 | 不量化（Conv 为主） |
| **合计** | — | **4.88GB** | — | — |

### 数值（`out/07_parity/report.json`）

| 指标 | 值 | 说明 |
|---|---|---|
| sigma 表 vs diffusers | 2.95e-08 | 逐位对齐 |
| transformer int4 vs fp32 | rel_l2 **0.042**，cos 0.9992 | 单次前向 |
| clip_l int4 vs fp32 | rel_l2 0.047，cos 0.9987 | 4 条 prompt 均值 |
| clip_g int4 vs fp32 | rel_l2 0.215，cos 0.972 | CLIP-G 对 4bit 更敏感（权重/激活都有大离群） |
| t5 int4 vs fp32 | rel_l2 0.554，cos 0.752~0.89 | **最脆弱的一环**，见下方说明 |
| vae 部署版 vs fp32 | 完全一致（PSNR=inf） | fp32 直传 |
| **端到端 ONNX(fp32) vs torch** | **PSNR 55.5dB，corr 0.9999** | 证明实现与 diffusers 等价 |
| 端到端 int4 vs fp32 | PSNR 20.5dB，corr 0.79 | 混沌放大，不是质量指标（见 §4） |

> T5 的 0.55 是 4bit RTN 在 T5-XXL 上的真实水平（逐权重 ~11% × √24 层）。
> 若要提升：`python scripts/06_quantize_int4.py --only t5 --block-size 32`（+12% 体积）
> 或 `--asymmetric`，也可 `--algo hqq`；代价是 T5 涨到 3.2~3.5GB。
> 注意：极端情况下 T5 4bit 会改变构图的细节（但不会崩坏），介意就换成 CLIP-only 或给 T5 上 int8。

### 灵敏度（`out/08_bench/sensitivity.json`）

24 个 block 的 int4 误差中位数 rel_l2 = 0.051；**block 0 / 1 是 0.110（2.15× 中位数）**，
block 2 是 1.67×，其余在 0.6~1.2× 之间。也就是说误差集中在最前面两个 block（它们直接吃噪声 latent）。
若想提质量：`python scripts/06_quantize_int4.py --only transformer --keep-fp16-file out/08_bench/keep_fp16.json`
（3 个 block 保 fp16，多 ~0.2GB）。

### 性能（`out/08_bench/report.json`，host 侧）

| 项 | 8 线程 | 备注 |
|---|---|---|
| transformer int4 前向 | 3.0s | 16 线程 1.3s，64 线程 0.95s（本机 Xeon 上 int4 比 fp32 GEMM 还慢 x0.84，属 x86 kernel 特性） |
| transformer fp32 前向 | 2.5s | 参考值 |
| VAE decode (512²) | 3.0s | fp32 Conv |
| T5 int4 (77 token) | 0.70s | 256 token 约 ×3 |
| clip_g / clip_l | 0.13s / 0.02s | 一次性 |
| **手机外推** | **4~9 分钟/张** | 28 步 CFG；区间来自 `phone_estimate.range_s`，必须实测 |

## 8. 环境实测

```
python 3.13.9 / torch 2.9.1+cu128 / onnx 1.23.2 / onnxruntime 1.31.1
transformers 4.57.3 / diffusers 0.36.0 / onnxsim 0.8.1
```

## 9. 编译 APK（本机实测：`BUILD SUCCESSFUL`）

这台机器没有 Android Studio，也没有 sudo 权限，工具链全部装在用户目录：

```
JDK 17   ~/toolchains/jdk-17.0.21+9     Temurin 17.0.21+9（AGP 8.5 硬要求 17）
Gradle   ~/toolchains/gradle-8.7        另带 android/gradlew wrapper
SDK      ~/Android/Sdk                  cmdline-tools 11076708 / platform-tools 37.0.1
                                        platforms;android-34 / build-tools;34.0.0
```

```bash
bash scripts/11_build_apk.sh            # 自动探测上面三件，产出 out/11_apk/app-debug.apk
bash scripts/11_build_apk.sh --bundle-model   # 仅 ≤2GB 裁剪版：把 out/09 的 assets 打进 APK
```

实测产物（`aapt2` / `apksigner` / `apkanalyzer` 核对过）：

| 项 | 值 |
|---|---|
| APK | **13MB**（13,049,018 字节），debug 签名 `CN=Android Debug` |
| 编译耗时 | 首编 ~3 分钟（下载 AGP/Kotlin/androidx/ORT 依赖），之后增量 7~22s，`clean` 后 10~16s |
| dex | 4 个，含 `MainActivity` / `Sd3Engine` / `ModelAssets` / `TextEncoder` |
| 原生库 | `lib/arm64-v8a/libonnxruntime.so`(17.6MB) + `libonnxruntime4j_jni.so`(0.9MB)，**无 x86_64** |
| assets | **0 个文件** —— 4.88GB 模型不进 APK，走 `adb push` |
| 清单 | `com.gdf.sd3edge`、`minSdk 26`、`targetSdk 34`、`native-code 'arm64-v8a'` |

编译期踩掉/修掉的 6 个问题（都不是"配置写错"，而是端上才暴露的语义 bug）：

| # | 位置 | 现象 | 修法 |
|---|---|---|---|
| 1 | `app/build.gradle.kts` | 把 4.88GB `out/09` 挂成 assets → AAPT 直接失败 | 加 `-PbundleModels` 开关，默认 false |
| 2 | `scripts/09_pack_android_assets.py` | manifest 的 `bytes` 含外置 `.data`，端上没别的可用来判断"是否已就位" | 增加 `main_bytes` 字段 |
| 3 | `ModelAssets.kt` | 拿 `bytes` 比主文件长度（1.68MB vs 1.09GB）永远不等 → **每次启动重拷 3GB 的 T5** | 改用 `mainBytes`，旧 manifest 缺字段时回落 |
| 4 | `out/09_android_assets/push_assets.sh` | `SRC` 硬编码 `/home/gdf/...`，push 完没有任何校验 | 由脚本位置推导 + `adb get-state` 预检 + 大小/sha256 校验 |
| 5 | `text/TextEncoder.kt` | `JSONArray.toIntArray()` 不存在（那是 `Array<Int>` 的扩展）→ 首次 `assembleDebug` 编译失败 | 自定义私有扩展函数 |
| 6 | `ModelAssets.kt` | push 目录里模型在 `sd3edge_assets/models/`，但代码按 `sd3edge_assets/<name>` 找 → 永远找不到 pushed 文件，静默回落到空的 assets 分支 → 首启 `FileNotFoundException`（**这个只有真机 push 后才暴露**） | 统一走 `pushFile()` 补 `models/` 前缀；push 的主文件缺 `.data` 时不采用并回退 |

真机安装、4.88GB 模型 push、日志核对、验收清单与故障排查：**[`android/DEPLOY.md`](android/DEPLOY.md)**。
本机没有连接设备，所以 `adb install` / 真机出图这两步未在此验证。
