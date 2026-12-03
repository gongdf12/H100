#!/usr/bin/env bash
# 一键跑完 00→06。00~04 默认绑 GPU1（把 GPU0 让给别人的进程），06 用两张卡。
set -euo pipefail
cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
PY="${PY:-.venv/bin/python}"
SCAN_MAX="${SCAN_MAX:-8}"          # >0 时额外扫描标准 MoE 的可行最大 batch（8 = 扫到 batch 8）
SEQ="${SEQ:-512}"
BATCH="${BATCH:-5}"
LORA_BATCH="${LORA_BATCH:-4}"

echo "=== [00] 环境与能力探测 ==="
$PY scripts/00_env_check.py

echo "=== [01] E×r 交叉点微基准 ==="
$PY scripts/01_moe_microbench.py

echo "=== [02] 标准 MoE 端到端：HF 逐专家 ==="
$PY scripts/02_e2e_standard_moe.py --impl hf --batch "$BATCH" --seq "$SEQ" --scan-max "$SCAN_MAX"

echo "=== [02] 标准 MoE 端到端：Grouped GEMM ==="
$PY scripts/02_e2e_standard_moe.py --impl grouped --batch "$BATCH" --seq "$SEQ" --scan-max "$SCAN_MAX"

echo "=== [03] LoRAMoE 端到端：loop / grouped / pad ==="
$PY scripts/03_e2e_lora_moe.py --impls loop,grouped,pad --batch "$LORA_BATCH" --seq "$SEQ"

echo "=== [04] 注意力四条路径 ==="
$PY scripts/04_attn_bench.py

echo "=== [06] DeepSpeed ZeRO（2 卡）batch 天花板 ==="
DS_GPUS="${DS_GPUS:-0,1}"
DS_SEQS="${DS_SEQS:-512,2048}"
DS_BATCHES="${DS_BATCHES:-2,3,4,5,6,7,8,10,12,16}"
# 数卡时要忽略上面的单卡绑定，否则 06 永远被判成"只有 1 张卡"
N_GPU="$(CUDA_VISIBLE_DEVICES="${DS_GPUS:-0,1}" $PY -c 'import torch;print(torch.cuda.device_count())' 2>/dev/null || echo 0)"
if [ "${SKIP_DS:-0}" = "1" ]; then
  echo "[06] 跳过（SKIP_DS=1）"
elif ! $PY -c "import deepspeed" >/dev/null 2>&1; then
  echo "[06] 跳过：未安装 deepspeed（pip install deepspeed）"
elif [ "$N_GPU" -lt 2 ]; then
  echo "[06] 跳过：需要 2 张卡，当前可见 $N_GPU 张"
else
  for impl in hf grouped; do
    CUDA_VISIBLE_DEVICES="$DS_GPUS" $PY -m torch.distributed.run --nproc_per_node=2 \
      --master_port="${DS_PORT:-29601}" scripts/06_ds_zero_batch_ceiling.py \
      --impl "$impl" --seqs "$DS_SEQS" --batches "$DS_BATCHES" \
      || echo "[06] $impl 失败，其余步骤继续（详见 /tmp 或终端日志）"
  done
fi

echo "=== [05] 汇总与验收门 ==="
$PY scripts/05_validate_and_report.py

echo "=== 完成：结果在 results/ ==="
