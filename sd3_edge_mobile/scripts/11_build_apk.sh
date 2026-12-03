#!/usr/bin/env bash
# 11：把 android/ 编成 app-debug.apk（整条链路不需要 Android Studio，命令行就够）。
#
#   bash scripts/11_build_apk.sh                # 默认：模型【不】打进 APK，部署时用 adb push（推荐）
#   bash scripts/11_build_apk.sh --bundle-model # 把 out/09_android_assets/assets 打进 APK
#                                               #   只有 ≤2GB 的裁剪版（比如去掉 T5）才这么干
#
# 依赖三件：JDK 17、Android SDK（platform 34 + build-tools 34.0.0）、Gradle 8.7。
# 脚本会自动探测（见下），探测不到就打印安装命令后退出。
# 产物：out/11_apk/app-debug.apk（约 13MB，含 arm64 的 libonnxruntime.so）
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
ANDROID_DIR="$ROOT/android"
OUT_DIR="$ROOT/out/11_apk"

BUNDLE=0
for arg in "$@"; do
  case "$arg" in
    --bundle-model) BUNDLE=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "未知参数: $arg（可用: --bundle-model）"; exit 2 ;;
  esac
done

# ------------------------------- 1. JDK 17 -------------------------------
# AGP 8.5 硬要求 17；JDK 8/11 会在 buildSrc 阶段就报 “invalid source release”。
jdk_ok() { [ -n "${1:-}" ] && [ -x "$1/bin/javac" ] && "$1/bin/java" -version 2>&1 | grep -q '"17'; }

JDK=""
for c in "${JAVA_HOME:-}" "$HOME"/toolchains/jdk-17* /usr/lib/jvm/java-17-openjdk-amd64 /usr/lib/jvm/java-17*; do
  if jdk_ok "$c"; then JDK="$c"; break; fi
done
if [ -z "$JDK" ] && jdk_ok "$(dirname "$(dirname "$(command -v javac 2>/dev/null || echo /nonexistent)")")"; then
  JDK="$(dirname "$(dirname "$(command -v javac)")")"
fi
if [ -z "$JDK" ]; then
  cat >&2 <<'EOF'
✗ 找不到 JDK 17（AGP 8.5 只认 17）。
  无 sudo 装到用户目录：
    mkdir -p ~/toolchains && cd ~/toolchains
    curl -LO https://mirrors.tuna.tsinghua.edu.cn/Adoptium/17/jdk/x64/linux/OpenJDK17U-jdk_x64_linux_hotspot_17.0.21_9.tar.gz
    tar xzf OpenJDK17U-jdk_x64_linux_hotspot_17.0.21_9.tar.gz
 然后重跑本脚本（会自己认出 ~/toolchains/jdk-17*），或 export JAVA_HOME=...
EOF
  exit 1
fi
export JAVA_HOME="$JDK"
export PATH="$JAVA_HOME/bin:$PATH"

# ------------------------------ 2. Android SDK ------------------------------
sdk_ok() {
  [ -n "${1:-}" ] && [ -d "$1/platforms/android-34" ] && [ -d "$1/build-tools/34.0.0" ]
}

SDK=""
# local.properties 优先（和 IDE 保持一致）
if [ -f "$ANDROID_DIR/local.properties" ]; then
  cand="$(sed -n 's/^sdk\.dir=//p' "$ANDROID_DIR/local.properties" | head -1)"
  if sdk_ok "$cand"; then SDK="$cand"; fi
fi
if [ -z "$SDK" ]; then
  for c in "${ANDROID_HOME:-}" "${ANDROID_SDK_ROOT:-}" "$HOME/Android/Sdk" /opt/android-sdk /usr/lib/android-sdk; do
    if sdk_ok "$c"; then SDK="$c"; break; fi
  done
fi
if [ -z "$SDK" ]; then
  cat >&2 <<'EOF'
✗ 找不到带 platform 34 + build-tools 34.0.0 的 Android SDK。
  无 sudo 装到用户目录（约 1.2GB）：
    mkdir -p ~/Android/Sdk/cmdline-tools && cd /tmp
    curl -LO https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip
    unzip -q commandlinetools-linux-11076708_latest.zip -d ~/Android/Sdk/cmdline-tools
    mv ~/Android/Sdk/cmdline-tools/cmdline-tools ~/Android/Sdk/cmdline-tools/latest
    export JAVA_HOME=<JDK17>            # sdkmanager 自己也要 JDK 17
    yes | ~/Android/Sdk/cmdline-tools/latest/bin/sdkmanager --sdk_root=$HOME/Android/Sdk --licenses
    yes | ~/Android/Sdk/cmdline-tools/latest/bin/sdkmanager --sdk_root=$HOME/Android/Sdk \
            "platform-tools" "platforms;android-34" "build-tools;34.0.0"
EOF
  exit 1
fi
export ANDROID_HOME="$SDK"
export ANDROID_SDK_ROOT="$SDK"
echo "SDK     = $SDK"
echo "JAVA    = $JAVA_HOME"

# 让 Gradle 也找到 SDK（local.properties 已被 .gitignore 忽略；每次重写以防路径漂移）
echo "sdk.dir=$SDK" > "$ANDROID_DIR/local.properties"

# ------------------------------- 3. Gradle -------------------------------
GRADLE_BIN=""
# 1) 优先用 wrapper —— 但只在本地已缓存 8.7 分发包时（否则它要联网下 130MB）
if [ -x "$ANDROID_DIR/gradlew" ] && ls -d "$HOME"/.gradle/wrapper/dists/gradle-8.7-bin* >/dev/null 2>&1; then
  GRADLE_BIN="$ANDROID_DIR/gradlew"
fi
# 2) 本机装好的 gradle 8.x（含 $GRADLE 显式指定）
if [ -z "$GRADLE_BIN" ]; then
  for c in "${GRADLE:-}" "$(command -v gradle 2>/dev/null || true)" "$HOME"/toolchains/gradle-8.*/bin/gradle /opt/gradle/bin/gradle; do
    if [ -n "$c" ] && [ -x "$c" ]; then GRADLE_BIN="$c"; break; fi
  done
fi
# 3) 都没有才退回 wrapper 联网下载（services.gradle.org 国内可能很慢）
if [ -z "$GRADLE_BIN" ] && [ -x "$ANDROID_DIR/gradlew" ]; then
  GRADLE_BIN="$ANDROID_DIR/gradlew"
  echo "本地没有 gradle-8.7，改用 ./gradlew（首次运行要下 ~130MB）"
fi
if [ -z "$GRADLE_BIN" ]; then
  echo "✗ 找不到 Gradle 8.7：curl -LO https://mirrors.cloud.tencent.com/gradle/gradle-8.7-bin.zip && unzip -q -d ~/toolchains" >&2
  exit 1
fi
echo "GRADLE  = $GRADLE_BIN"

# ------------------------------- 4. 编译 -------------------------------
PROPS=()
if [ "$BUNDLE" = "1" ]; then
  echo "⚠ -PbundleModels=true：把 4.88GB 的 out/09_android_assets/assets 打进 APK，AAPT 大概率失败"
  PROPS+=("-PbundleModels=true")
fi

cd "$ANDROID_DIR"
"$GRADLE_BIN" --no-daemon --console=plain :app:assembleDebug "${PROPS[@]+"${PROPS[@]}"}"

# ------------------------------- 5. 自检 -------------------------------
APK_SRC="$ANDROID_DIR/app/build/outputs/apk/debug/app-debug.apk"
[ -f "$APK_SRC" ] || { echo "✗ 编译没产出 $APK_SRC" >&2; exit 1; }
mkdir -p "$OUT_DIR"
cp -f "$APK_SRC" "$OUT_DIR/app-debug.apk"
APK="$OUT_DIR/app-debug.apk"

echo ""
echo "────── APK 自检 ──────"
printf '体积       : %s\n' "$(du -h "$APK" | cut -f1)"
printf 'sha256     : %s\n' "$(sha256sum "$APK" | cut -d' ' -f1)"
# 只列一次：set -o pipefail 下 `unzip -l | grep -q` 会因 grep 提前退出触发 SIGPIPE(141)，
# 明明命中也会被当成失败。
APK_LIST="$(unzip -l "$APK")"
if grep -q 'lib/arm64-v8a/libonnxruntime.so' <<<"$APK_LIST"; then
  echo "arm64 ORT  : ok"
else
  echo "✗ APK 里没有 lib/arm64-v8a/libonnxruntime.so（ORT AAR 没参与打包？）" >&2
  exit 1
fi
if grep -q 'lib/x86_64/' <<<"$APK_LIST"; then
  echo "⚠ APK 里混进了 x86_64 原生库（abiFilters 没生效，包会大一倍）" >&2
fi
if grep -q '\.onnx$' <<<"$APK_LIST"; then
  echo "内嵌模型   : 是（bundleModels=true）"
else
  echo "内嵌模型   : 否（用 bash out/09_android_assets/push_assets.sh 部署，见 android/DEPLOY.md）"
fi
echo "产物       : $APK"
