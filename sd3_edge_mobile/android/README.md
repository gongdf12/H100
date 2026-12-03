# SD3-Edge Android（INT4 / W4A16）

把 `out/09_android_assets/assets/` 里的模型跑起来的最小可用 App。

```
app/src/main/java/com/gdf/sd3edge/
├── MainActivity.kt        单屏 UI（prompt → 512×512）
├── Sd3Engine.kt           text encode → N 步 CFG 去噪 → VAE decode
├── ModelAssets.kt         assets/adb push 两种资产来源 + sha256 校验
├── Sd3Config.kt           解析 sd3_manifest.json（端上不硬编码任何模型细节）
├── FlowMatchScheduler.kt  FlowMatch Euler（与 diffusers 逐位对齐）
└── text/
    ├── ClipBpe.kt          纯 Kotlin CLIP byte-level BPE
    ├── T5Unigram.kt        纯 Kotlin SentencePiece Unigram（Viterbi）
    └── TextEncoder.kt      CLIP-L/CLIP-G/T5 三个 ONNX + joint embed 拼装 + 启动自检
```

## 1. 环境要求

| 项 | 版本 / 说明 |
|---|---|
| JDK | **17**（AGP 8.5 硬要求，JDK 8/11 会直接报错） |
| Android Studio | Koala (2024.1.1) 或更新；或命令行 `gradle 8.7+` |
| AGP / Kotlin | 8.5.2 / 1.9.24（已写入 `build.gradle.kts`） |
| compileSdk / minSdk | 34 / 26 |
| ABI | `arm64-v8a`（ORT 只带 arm64 的 native 库，真机才用得上） |
| ONNX Runtime | `com.microsoft.onnxruntime:onnxruntime-android:1.20.0`（与 host 侧 1.31 的算子集兼容：MatMulNBits 从 1.17 起稳定） |

> 本仓库所在的 Linux 机器**没有 Android Studio，也没有预装 SDK**；工具链是按“无 sudo、全用户目录”方式装的
> （`~/toolchains/jdk-17.0.21+9`、`~/toolchains/gradle-8.7`、`~/Android/Sdk`）。
> 因此下面的命令行构建路径是**实测过**的，不是纸上配置。

### 命令行构建（实测 `BUILD SUCCESSFUL`）

```bash
bash scripts/11_build_apk.sh       # 自动探测 JDK17 / SDK / Gradle，产出 out/11_apk/app-debug.apk
```

实测结果（本仓库开发机）：

```
SDK     = /home/gdf/Android/Sdk
JAVA    = /home/gdf/toolchains/jdk-17.0.21+9
GRADLE  = /home/gdf/toolchains/gradle-8.7/bin/gradle
BUILD SUCCESSFUL in 16s          # 首编含下载依赖约 3 分钟，clean 后 10~16s
体积 13M / arm64 ORT : ok / 内嵌模型 : 否
```

* 也能用 `android/gradlew`（wrapper 已生成，首次会下 ~130MB 分发包）或直接用 Android Studio 打开 `android/`。
* 真机安装 + 4.88GB 模型 push + 日志核对 + 故障排查：见 **[`DEPLOY.md`](DEPLOY.md)**。

## 2. 模型资产怎么放（三选一）

`scripts/09_pack_android_assets.py` 生成的 `out/09_android_assets/assets/` 结构：

```
assets/
├── sd3_manifest.json                  ← 尺寸/sha256/sigma 表/pad id，全部从这里读
├── models/
│   ├── transformer_int4.onnx(+.data)   ~1.1GB
│   ├── clip_l_int4.onnx(+.data)        ~0.19GB
│   ├── clip_g_int4.onnx(+.data)        ~0.58GB
│   ├── t5_int4.onnx(+.data)            ~2.9GB
│   └── vae_decoder.onnx                ~0.19GB     （fp32，见第 6 节）
└── tokenizers/{tokenizer,tokenizer_2,tokenizer_3}/ + tokenizer_selftest.json
```

### (a) 打进 APK（仅适合 ≤2GB / 去掉 T5）

默认**不打包**（`out/09` 有 4.88GB，AAPT 会直接失败）。要内嵌就显式打开开关：

```bash
bash scripts/11_build_apk.sh --bundle-model     # = gradle :app:assembleDebug -PbundleModels=true
```

打开后 `build.gradle.kts` 会把 `../../out/09_android_assets/assets` 挂进 assets，并且已配置：

```kotlin
androidResources { noCompress += listOf("onnx", "data", "json", "model") }
```

**必须 noCompress**：否则 AAPT 会 deflate 压缩，运行时要么整包解压到内存（2.6GB 直接 OOM），
要么 ORT 无法对 `.data` 做 mmap。
### (b) adb push（推荐，4GB 也没问题）

```bash
bash out/09_android_assets/push_assets.sh
# 等价于：
# adb push out/09_android_assets/assets/. \
#   /sdcard/Android/data/com.gdf.sd3edge/files/sd3edge_assets/
```

脚本会先 `adb get-state` 检查设备，push 完自动校验（全量比大小 + <256MB 文件比 sha256），
最后打印 `全部校验通过`。完整部署流程（含故障排查表）见 [`DEPLOY.md`](DEPLOY.md)。

`ModelAssets` 的查找顺序：`getExternalFilesDir()/sd3edge_assets` → `assets/`。
push 进去的文件**不需要 root、不需要 run-as**，也不占 APK 体积。

### (c) Play Asset Delivery（上架才需要）

`transformer_int4.onnx` + `t5_int4.onnx` 合计 ~4GB，超过 AAB 的 4GB 单包限制会很危险。
上架场景请把它们放进 `install-time` 以外的 asset pack，或首启动下载（manifest 里已有 sha256，可直接校验）。

## 3. 首次启动会发生什么

1. 读 `sd3_manifest.json`（体积/形状/采样参数/分词器 pad id）。
2. 分词器自检：用 `tokenizer_selftest.json` 的 16 条 prompt 跑自己的 Kotlin 分词实现，
   与 host 侧 HF 的输出逐 id 比较。**T5 不一致就自动降级 `t5=off`**（CLIP-only，质量差但不会乱）。
3. 如果模型不在 `sd3edge_assets`，就从 `assets/` 展开到 `filesDir/models`，边复制边算 sha256，
   不一致立即删除并报错（避免"半个文件"导致的诡异崩溃）。
4. 建 ORT session（transformer int4），**只用 CPU EP**。

## 4. 内存与性能

* 4bit 模型常驻内存约 **1.3GB**（transformer 1.1 + VAE 0.19），文本编码器峰值再 +3.7GB。
* `TextEncoder.close()` 在 prompt 编码完成后立即释放 CLIP/T5，去噪阶段只剩 transformer。
  这是能在 8GB 机器上跑起来的关键。
* **RAM ≥ 8GB**（12GB 更稳）。低于 6GB 基本会 OOM。
* 单步耗时 = 2 次 transformer 前向（CFG 的 uncond+cond 合成一个 batch=2）。
  参考：host 单核外推 + 实测校准见 `out/08_bench/report.json` 里的 `phone_estimate`。
* `intra_op_threads` 默认 4。8 核以上的机型可以试 6，但功耗会明显上升。
* T5 长度：默认 256 token（与 diffusers 一致，最忠实）。`Sd3Engine.generate(t5Length=77)`
  可以把文本编码耗时砍到 ~1/3（T5 图 seq 维是动态的，任意长度都能跑）。

## 5. 为什么只能 CPU EP

`MatMulNBits`（4bit 权重）**没有 NNAPI / QNN / XNNPACK 的 kernel**。挂上去只会：
要么 fallback 到 CPU（白折腾），要么整图不被接受而报错。
所以 `SessionOptions` 里不加任何 `addNnapi()` / `addQnn()`。

## 6. 已知限制

1. 分辨率固定 512×512（VAE 图按 512 导出；`dynamic_hw=false`，改分辨率要重新导出 + 重新验证）。
2. CFG 必须 batch=2；guidance_scale ≤ 1 时自动走 batch=1（省一半时间，但质量下降）。
3. VAE 是 fp32：fp16 在 ORT-CPU 上每个 Conv 都要插 Cast，实测慢 100× 以上。
4. 负向 prompt 是空串（与 diffusers 的 `negative_prompt=None` 一致）。
5. 中英混排出图会差一些：T5 词表对 CJK 覆盖很少（多数汉字是 `<unk>`），这是模型本身的限制。

## 7. 调试

```bash
adb logcat -s Sd3Assets Sd3Text Sd3Engine MainActivity
```

* `Sd3Text` 会打印分词自检结果：`CLIP 32/32, T5 16/16 → t5=on`。
  如果 T5 不是 16/16，先看 host 侧 `python scripts/10_tokenizer_parity.py --verbose`。
* 出图和 host 不一致时，先比对 `out/07_parity/onnx_int4.png` 与 `torch_golden.png`（同一 seed/prompt）。
  手机端随机种子是 Python `random` 风格，**与 numpy 的 latents 数值不同**，所以手机出图不会和 host 逐像素相同，
  但构图/画质应当一致。要做像素级比对，请把 host 的 latents 存成二进制后用 `adb push` 喂给 App（未内置）。
