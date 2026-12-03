#!/usr/bin/env bash
# 一键跑完 00→10。每一步都可以单独跑（脚本互不依赖内部状态，只靠 out/ 传文件）。
#
#   bash scripts/run_all.sh              # 全流程（含 T5-XXL，约 40~60 分钟，需 ~60GB 磁盘余量）
#   bash scripts/run_all.sh --no-t5      # 跳过 T5（CLIP-only 兜底，快很多，质量会掉）
#   bash scripts/run_all.sh --fast       # 跳过数值比对与端到端，只出产物
#   bash scripts/run_all.sh --e2e        # 07 里加上端到端图像比对（慢 ~20 分钟，但这是唯一能证明"实现等价"的检查）
#
# 失败即停（set -e），日志在 /tmp/sd3_edge_<step>.log
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
T5_MODE="xxl"
FAST=0
E2E=""

for arg in "$@"; do
  case "$arg" in
    --no-t5) T5_MODE="none" ;;
    --fast) FAST=1 ;;
    --e2e) E2E="--full" ;;
    *) echo "未知参数: $arg"; exit 2 ;;
  esac
done

step() {
  local name="$1"; shift
  echo ""
  echo "════════════════════════════════════════════════════════════"
  echo "▶ $name"
  echo "════════════════════════════════════════════════════════════"
  local log="/tmp/sd3_edge_${name%%_*}.log"
  "$@" 2>&1 | tee "$log"
}

step 00_check_env.py        python scripts/00_check_env.py
step 01_load_and_save.py    python scripts/01_load_and_save.py
step 02_pad_ffn.py          python scripts/02_pad_ffn.py
step 03_export_transformer.py python scripts/03_export_transformer.py
step 04_export_vae.py       python scripts/04_export_vae.py
step 05_export_text_encoders.py python scripts/05_export_text_encoders.py --t5-mode "$T5_MODE"

if [ "$FAST" = "1" ]; then
  step 06_quantize_int4.py  python scripts/06_quantize_int4.py
else
  step 06_quantize_int4.py  python scripts/06_quantize_int4.py
  step 07_validate_parity.py python scripts/07_validate_parity.py $E2E
  step 08_benchmark_host.py python scripts/08_benchmark_host.py
fi

step 09_pack_android_assets.py python scripts/09_pack_android_assets.py
step 10_tokenizer_parity.py    python scripts/10_tokenizer_parity.py

echo ""
echo "✅ 全部完成。产物："
du -sh "$ROOT/out"/* 2>/dev/null || true
