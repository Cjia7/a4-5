#!/usr/bin/env bash
# 对 dpo_full 训练目录下所有 checkpoint 依次做 MBPP 评测，并保存结果。
#
# 训练目录: dpo/outputs/train_full_dpo_full/checkpoint-*
# 评测输出: dpo/outputs/eval_full_dpo_full/
#   ├── checkpoint_400/mbpp_metrics.json
#   ├── checkpoint_800/mbpp_metrics.json
#   ├── ...
#   ├── final/mbpp_metrics.json          # 最新 step (checkpoint-3348)
#   └── all_checkpoints_summary.jsonl    # 汇总
# 日志:     dpo/log/full/eval_train_full_dpo_full.log
# GPU 记录: dpo/gpu/full/eval_train_full_dpo_full.csv
#
# 用法:
#   GPU_ID=0 bash dpo/scripts/archive/eval_all_checkpoints_dpo_full.sh
#
# 只评测尚未出结果的 checkpoint（默认）:
#   SKIP_EXISTING=1 GPU_ID=0 bash dpo/scripts/archive/eval_all_checkpoints_dpo_full.sh
#
# 强制重跑全部:
#   FORCE=1 GPU_ID=0 bash dpo/scripts/archive/eval_all_checkpoints_dpo_full.sh
#
# 自定义训练/评测目录:
#   TRAIN_OUTPUT_DIR=dpo/outputs/train_full_dpo_full \
#   EVAL_ROOT=dpo/outputs/eval_full_dpo_full \
#   GPU_ID=0 bash dpo/scripts/archive/eval_all_checkpoints_dpo_full.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export METHOD="dpo_full"
export TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-dpo/outputs/train_full_dpo_full}"
export EVAL_ROOT="${EVAL_ROOT:-dpo/outputs/eval_full_dpo_full}"
export GPU_ID="${GPU_ID:-0}"
export SKIP_EXISTING="${SKIP_EXISTING:-1}"
export FORCE="${FORCE:-0}"
export BATCH_SIZE="${BATCH_SIZE:-8}"

exec bash "${SCRIPTS_DIR}/eval_all_checkpoints_method_full.sh" "$@"
