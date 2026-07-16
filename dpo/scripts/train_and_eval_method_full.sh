#!/usr/bin/env bash
# 一键：指定方法的正式训练 + 全部 checkpoint MBPP 评测
#
# 用法:
#   METHOD=dpo_lora GPU_ID=0 bash dpo/scripts/train_and_eval_method_full.sh
#
# 若已有训练结果，只评估:
#   METHOD=kto SKIP_TRAIN=1 GPU_ID=0 bash dpo/scripts/train_and_eval_method_full.sh
#
# 自定义 checkpoint 间隔 / 总步数:
#   METHOD=orpo MAX_STEPS=800 SAVE_STEPS=400 GPU_ID=0 bash dpo/scripts/train_and_eval_method_full.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib_method_full.sh
source "${SCRIPT_DIR}/lib_method_full.sh"

DPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"

METHOD="${METHOD:?METHOD is required (dpo_full|dpo_lora|kto|orpo)}"
resolve_method "${METHOD}"

GPU_ID="${GPU_ID:-0}"
SAVE_STEPS="${SAVE_STEPS:-400}"
MAX_STEPS="${MAX_STEPS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${METHOD_OUTPUT_DIR}}"
EVAL_ROOT="${EVAL_ROOT:-${METHOD_EVAL_ROOT}}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

cd "${PROJECT_ROOT}"

if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  echo "========== Phase 1: ${METHOD} Training =========="
  METHOD="${METHOD}" GPU_ID="${GPU_ID}" OUTPUT_DIR="${OUTPUT_DIR}" SAVE_STEPS="${SAVE_STEPS}" \
    MAX_STEPS="${MAX_STEPS}" \
    bash "${SCRIPT_DIR}/train_method_full.sh"
fi

echo ""
echo "========== Phase 2: MBPP Evaluation (All Checkpoints) =========="
METHOD="${METHOD}" TRAIN_OUTPUT_DIR="${OUTPUT_DIR}" EVAL_ROOT="${EVAL_ROOT}" GPU_ID="${GPU_ID}" \
  bash "${SCRIPT_DIR}/eval_all_checkpoints_method_full.sh"

echo ""
echo "========== Pipeline Complete (${METHOD}) =========="
echo "  Train output : ${OUTPUT_DIR}"
echo "  Eval results : ${EVAL_ROOT}"
echo "  Train log    : dpo/log/full/${METHOD_RUN_NAME}.log"
echo "  Train GPU    : dpo/gpu/full/${METHOD_RUN_NAME}.csv"
echo "  Eval log     : dpo/log/full/eval_${METHOD_RUN_NAME}.log"
echo "  Eval GPU     : dpo/gpu/full/eval_${METHOD_RUN_NAME}.csv"
echo "  Summary      : ${EVAL_ROOT}/all_checkpoints_summary.jsonl"
