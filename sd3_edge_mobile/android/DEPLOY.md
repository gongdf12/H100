# 真机部署（APK 13MB + 模型 4.88GB）

两件事要分开做：**APK 很小**（13MB，只有 Kotlin dex + arm64 的 ORT so），
**模型很大**（4.88GB），所以模型不打进 APK，而是 `adb push` 到 App 的外部私有目录。

在**手机连着的机器**上执行下面 4 步即可。本仓库的开发机没有设备，只验证到"APK 能编译、自检通过"。

---

## 0. 前置条件

| 项 | 要求 |
|---|---|
| 手机 | arm64-v8a，Android 8.0+（`minSdk 26`），RAM **≥ 8GB**（12GB 更稳） |
| 剩余存储 | **≥ 5.5GB**（4.88GB 模型 + 300MB 余量） |
| USB 调试 | 打开；`adb devices` 里状态必须是 `device`（不是 `unauthorized`） |
| 开发机 | JDK 17 + Android SDK(platform 34 / build-tools 34.0.0) + Gradle 8.7；`scripts/11_build_apk.sh` 会自动探测并给安装命令 |

```bash
adb devices          # 只有一行 device 才继续
```

---

## 1. 编译 APK

```bash
cd /path/to/sd3_edge_mobile
bash scripts/11_build_apk.sh
```

输出（实测）：

```
SDK     = /home/gdf/Android/Sdk
JAVA    = /home/gdf/toolchains/jdk-17.0.21+9
GRADLE  = /home/gdf/toolchains/gradle-8.7/bin/gradle
BUILD SUCCESSFUL in 16s
────── APK 自检 ──────
体积       : 13M
sha256     : 6337f241d7da8bad19a67f09c32b3fc689e9292be5434c7e22c49862b670dc68
arm64 ORT  : ok
内嵌模型   : 否（用 bash out/09_android_assets/push_assets.sh 部署）
产物       : out/11_apk/app-debug.apk
```

> sha256 只在你改过源码/依赖后才会变，**以脚本实际输出为准**，不要拿文档里的值去核对设备。

要点：

* **必须 JDK 17**。AGP 8.5 用 JDK 8/11 会在配置阶段就失败（`invalid source release: 17`）。
* `内嵌模型 : 否` 是正确的。`-PbundleModels=true` 才会把 `out/09_android_assets/assets` 挂进 assets，
  4.88GB 会让 AAPT 直接失败——只有"去掉 T5、≤2GB"的裁剪版才用。
* 自检里 `arm64 ORT : ok` 说明 `com.microsoft.onnxruntime:onnxruntime-android` 的 native 库进了包；
  若这一行报错，别往下部署（装了也跑不起来）。
* APK 里的 `classes*.dex` 共 4 个，`com.gdf.sd3edge.MainActivity` / `Sd3Engine` / `TextEncoder` 都在（`apkanalyzer dex packages` 可查）。
* 用 `./gradlew` 也行（wrapper 已在 `android/` 里，首次会下 ~130MB 的 Gradle 分发包）。

---

## 2. 安装 APK

```bash
adb install -r out/11_apk/app-debug.apk
```

* `-r` = 覆盖安装，**保留**已 push 的模型。
* debug 包用的是本机 `~/.android/debug.keystore`。换一台机器重新编译后再覆盖安装会报
  `INSTALL_FAILED_UPDATE_INCOMPATIBLE`（签名不一致）→ 先 `adb uninstall com.gdf.sd3edge`，
  但这会连模型一起删掉，**装完要重新 push**。
* 也可以只装不启（避免首启去 assets 找模型报错）：装完直接做第 3 步。

---

## 3. 推模型（4.88GB，这一步不能省）

```bash
bash out/09_android_assets/push_assets.sh
```

脚本做的事（都可以手工等价执行）：

```bash
PKG=com.gdf.sd3edge
DEST=/sdcard/Android/data/$PKG/files/sd3edge_assets
adb shell mkdir -p "$DEST"                              # Android 11+ 目录不存在会直接失败
adb push out/09_android_assets/assets/. "$DEST/"         # 约 2~5 分钟（USB3）
# 校验：先全量比大小，再对 <256MB 的文件算 sha256
adb shell stat -c %s "$DEST/models/transformer_int4.onnx"   # 应 = 1683576（不是 1.09GB！见下）
```

设备端目录结构必须和 `out/09_android_assets/assets/` 一模一样：

```
$DEST/sd3_manifest.json
$DEST/models/transformer_int4.onnx + transformer_int4.onnx.data   ← 注意 models/ 这一层
$DEST/models/{clip_l,clip_g,t5}_int4.onnx(+.data)、vae_decoder.onnx
$DEST/tokenizers/tokenizer/{vocab.json,merges.txt,tokenizer_config.json,special_tokens_map.json}
$DEST/tokenizers/tokenizer_2/...      ← CLIP tokenizer
$DEST/tokenizers/tokenizer_3/{spiece.model,tokenizer.json,...}     ← T5 tokenizer
$DEST/tokenizers/tokenizer_selftest.json
```

App 端是按 `models/<name>` 找 pushed 文件的（`sd3_manifest.json` 里的 `name` 只有裸文件名），
所以**少掉 `models/` 这一层就会静默回落到 assets 分支**；没内嵌模型时表现为首启直接
`FileNotFoundException: models/transformer_int4.onnx`。

* 目标目录是 `getExternalFilesDir(null)/sd3edge_assets`，属于 App 的**外部私有目录**：
  **不需要 root，也不需要 `run-as`**，卸载 App 时系统会一起删掉。
* 设备端核对用的参考值（`out/09_android_assets/assets/sd3_manifest.json`）：

  | 文件 | `main_bytes`（主文件） | `bytes`（主文件+.data） |
  |---|---|---|
  | `transformer_int4.onnx(.data)` | 1,683,576 | 1,092,944,556 |
  | `clip_l_int4.onnx(.data)` | 299,129 | 200,909,945 |
  | `clip_g_int4.onnx(.data)` | 858,883 | 611,178,243 |
  | `t5_int4.onnx(.data)` | 604,207 | 3,132,463,151 |
  | `vae_decoder.onnx` | 198,299,727 | 同左（无外置权重） |

* 脚本最后会打印 `全部校验通过`。**没通过就别启动 App**，半个 `.data` 会让 ORT 报错或产出噪声图。
* 手工 push 时注意源路径末尾的 `/.`：`adb push src/. dst/` 是把**内容**推进去，
  `adb push src dst/` 会变成 `dst/src`（多一层目录，App 就找不到 manifest 了）。

---

## 4. 运行与观察

```bash
adb shell am start -n com.gdf.sd3edge/.MainActivity
adb logcat -s Sd3Assets Sd3Text Sd3Engine MainActivity
```

### 4.1 首启应该看到的日志

```
Sd3Text  : tokenizer selftest: CLIP 32/32, T5 16/16 → t5=on
Sd3Assets: 使用 adb push 的模型: /storage/emulated/0/Android/data/com.gdf.sd3edge/files/sd3edge_assets/models/...
```

* 第二行是关键：出现 `使用 adb push 的模型` 才说明走的是 push 路线；
  如果它显示 "展开 assets"，说明 push 目录没被认到（路径/权限/文件名不对）。
* UI 上依次是 `校验分词器…` → `CLIP 32/32, T5 16/16 → t5=on` → `加载 transformer (int4)…` → `就绪（t5=on，512px）`。
* `T5 n/16 → t5=off` 只是降级成 CLIP-only（能跑，质量下降），排查用 host 侧
  `python scripts/10_tokenizer_parity.py --verbose`。

### 4.2 出图

* 默认 28 步（`sd3_manifest.json` → `sampling.num_inference_steps`，`guidance_scale=4.5`，`shift=3.0`），
  单步 = 2 次 transformer 前向（uncond+cond 合成 batch=2）。
* 预估 **4~9 分钟/张**（8 核；区间来自 `out/08_bench/report.json` 的 `phone_estimate`，必须按实测校准）。
  ！首次出图还要加上 T5 编码（256 token，~10~20s）和 session 初始化。
* 图只显示在 `ImageView` 里，**不落盘、不进相册**（demo 没做保存）。

---

## 5. 验收清单

| # | 检查 | 期望 |
|---|---|---|
| 1 | `adb install -r` | `Success` |
| 2 | `adb shell ls -l /sdcard/Android/data/com.gdf.sd3edge/files/sd3edge_assets/models \| wc -l` | 9（5 个主文件 + 4 个 `.data`） |
| 3 | `bash out/09_android_assets/push_assets.sh` 结尾 | `全部校验通过` |
| 4 | logcat `Sd3Text` | `CLIP 32/32, T5 16/16 → t5=on` |
| 5 | logcat `Sd3Assets` | `使用 adb push 的模型` |
| 6 | UI 状态 | 停在 `就绪（t5=on，512px）`，按钮可点 |
| 7 | 出图 | 512×512，用时落在 4~9 分钟区间 |

---

## 6. 故障排查（按真机最常见的先后顺序）

| 现象 | 原因 | 处理 |
|---|---|---|
| `INSTALL_FAILED_UPDATE_INCOMPATIBLE` | 换机编译 → 签名不同 | `adb uninstall com.gdf.sd3edge` 后重装 + **重新 push 模型** |
| `INSTALL_FAILED_INSUFFICIENT_STORAGE` | 空间不足 | 清理到 ≥5.5GB |
| `adb: error: failed to copy ... No such file or directory` | 目标目录不存在 | `adb shell mkdir -p /sdcard/Android/data/com.gdf.sd3edge/files/sd3edge_assets`（或先启动一次 App） |
| 启动即 `初始化失败：manifest ...` / 找不到 `sd3_manifest.json` | 没 push 也没内嵌 | 执行第 3 步 |
| 推完模型后 App 仍去"展开 assets"，报 `FileNotFoundException: models/transformer_int4.onnx` | push 的目录层级不对：模型必须在 `<dest>/models/` 下（`adb push src dst` 少了末尾 `/.` 会多套一层 `assets/`） | 重推：`adb push out/09_android_assets/assets/. "$DEST/"`，然后 `adb shell ls "$DEST"` 应看到 `models/ tokenizers/ sd3_manifest.json` |
| `UnsatisfiedLinkError: dlopen failed: ... libonnxruntime.so` | 装在 x86 模拟器 / arm32 设备上 | 只能 arm64-v8a 真机 |
| 每次启动都"展开"几 GB（日志有复制进度） | `sd3_manifest.json` 里没有 `main_bytes`（旧版 09 产物），端上拿总字节数去比主文件长度 | 重跑 `python scripts/09_pack_android_assets.py --link`，重装 App |
| 进程被杀 / `OutOfMemoryError` | RAM < 8GB，或 T5 没被释放 | 换 ≥8GB 机器；把 `Sd3Engine.generate(t5Length=77)` 用上（T5 耗时/内存都 ÷3） |
| 出图很慢（>15 分钟） | 降频 / 中端 SoC / `intra_op_threads` 太低 | `sd3_manifest.json` 的 `android.intra_op_threads` 4→6（或 `configs/export_sd3_pruned.json` 里同名字段后重跑 09）；插电、关省电 |
| 出图有噪点/糊 | T5 4bit 影响（rel_l2 0.55） | `python scripts/06_quantize_int4.py --only t5 --block-size 32` 或 `t5=off` 对照 |

---

## 7. 清理

```bash
adb shell rm -rf /sdcard/Android/data/com.gdf.sd3edge/files/sd3edge_assets   # 只删模型
adb uninstall com.gdf.sd3edge                                                # 删 App（含模型）
```
