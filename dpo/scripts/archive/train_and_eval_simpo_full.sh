#!/usr/bin/env bash
# 一键：正式 SimPO 训练 + 全部 checkpoint MBPP 评测
#
# 用法:
#   GPU_ID=0 bash dpo/scripts/archive/train_and_eval_simpo_full.sh
#
# 若已有训练结果，只评估:
#   SKIP_TRAIN=1 GPU_ID=0 bash dpo/scripts/archive/train_and_eval_simpo_full.sh
#
# 自定义 checkpoint 间隔:
#   SAVE_STEPS=558 GPU_ID=0 bash dpo/scripts/archive/train_and_eval_simpo_full.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DPO_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"

GPU_ID="${GPU_ID:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-dpo/outputs/train_lora_simpo_full}"
EVAL_ROOT="${EVAL_ROOT:-dpo/outputs/eval_lora_simpo_full}"
SAVE_STEPS="${SAVE_STEPS:-400}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

cd "${PROJECT_ROOT}"

if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  echo "========== Phase 1: SimPO Training =========="
  GPU_ID="${GPU_ID}" OUTPUT_DIR="${OUTPUT_DIR}" SAVE_STEPS="${SAVE_STEPS}" \
    bash "${SCRIPT_DIR}/train_simpo_full.sh"
fi

echo ""
echo "========== Phase 2: MBPP Evaluation (All Checkpoints) =========="
TRAIN_OUTPUT_DIR="${OUTPUT_DIR}" EVAL_ROOT="${EVAL_ROOT}" GPU_ID="${GPU_ID}" \
  bash "${SCRIPT_DIR}/eval_all_checkpoints_simpo_full.sh"

echo ""
echo "========== Pipeline Complete =========="
echo "  Train output : ${OUTPUT_DIR}"
echo "  Eval results : ${EVAL_ROOT}"
echo "  Train log    : dpo/log/train_lora_simpo_full.log"
echo "  Train GPU    : dpo/gpu/train_lora_simpo_full.csv"
echo "  Eval log     : dpo/log/eval_lora_simpo_full.log"
echo "  Eval GPU     : dpo/gpu/eval_lora_simpo_full.csv"
echo "  Summary      : ${EVAL_ROOT}/all_checkpoints_summary.jsonl"
