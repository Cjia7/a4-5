#!/usr/bin/env bash
# 一键：按 config 训练（定期存 checkpoint）+ 全部 checkpoint MBPP 评测
#
# 用法:
#   METHOD=ppo_full GPU_ID=0 bash rl/scripts/train_and_eval.sh
#   METHOD=ppo_v2   GPU_ID=0 bash rl/scripts/train_and_eval.sh
#   METHOD=grpo     GPU_ID=0 bash rl/scripts/train_and_eval.sh
#
# 若已有训练结果，只评估:
#   METHOD=ppo_v2 SKIP_TRAIN=1 GPU_ID=0 bash rl/scripts/train_and_eval.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib_method.sh
source "${SCRIPT_DIR}/lib_method.sh"

RL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${RL_DIR}/.." && pwd)"

METHOD="${METHOD:?METHOD is required (ppo_full|ppo_v2|grpo)}"
resolve_method "${METHOD}"

GPU_ID="${GPU_ID:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-${METHOD_OUTPUT_DIR}}"
EVAL_ROOT="${EVAL_ROOT:-${METHOD_EVAL_ROOT}}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

cd "${PROJECT_ROOT}"

if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  echo "========== Phase 1: ${METHOD} Training =========="
  METHOD="${METHOD}" GPU_ID="${GPU_ID}" OUTPUT_DIR="${OUTPUT_DIR}" \
    bash "${SCRIPT_DIR}/train.sh"
fi

echo ""
echo "========== Phase 2: MBPP Evaluation (all checkpoints) =========="
METHOD="${METHOD}" \
TRAIN_OUTPUT_DIR="${OUTPUT_DIR}" \
EVAL_ROOT="${EVAL_ROOT}" \
SKIP_EXISTING="${SKIP_EXISTING:-1}" \
FORCE="${FORCE:-0}" \
GPU_ID="${GPU_ID}" \
bash "${SCRIPT_DIR}/eval_all_checkpoints.sh"

echo ""
echo "========== Pipeline Complete (${METHOD}) =========="
echo "  Train output : ${OUTPUT_DIR}"
echo "  Eval results : ${EVAL_ROOT}"
echo "  Summary      : ${EVAL_ROOT}/all_checkpoints_summary.jsonl"
