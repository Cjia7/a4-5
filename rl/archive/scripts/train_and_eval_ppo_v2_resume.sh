#!/usr/bin/env bash
# 从 checkpoint-489 继续 PPO v2 训练，并评测新增 checkpoint。
#
# 用法:
#   GPU_ID=0 bash rl/scripts/train_and_eval_ppo_v2_resume.sh
#
# 只评测（跳过续训）:
#   SKIP_TRAIN=1 GPU_ID=0 bash rl/scripts/train_and_eval_ppo_v2_resume.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${RL_DIR}/.." && pwd)"

GPU_ID="${GPU_ID:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-rl/outputs/train_lora_ppo_v2}"
EVAL_ROOT="${EVAL_ROOT:-rl/outputs/eval_lora_ppo_v2}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

cd "${PROJECT_ROOT}"

if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  echo "========== Phase 1: PPO v2 Resume Training =========="
  GPU_ID="${GPU_ID}" OUTPUT_DIR="${OUTPUT_DIR}" bash "${SCRIPT_DIR}/train_rl_ppo_v2_resume.sh"
fi

echo ""
echo "========== Phase 2: MBPP Evaluation (all checkpoints) =========="
TRAIN_OUTPUT_DIR="${OUTPUT_DIR}" \
EVAL_ROOT="${EVAL_ROOT}" \
SKIP_EXISTING="${SKIP_EXISTING:-1}" \
FORCE="${FORCE:-0}" \
GPU_ID="${GPU_ID}" \
bash "${SCRIPT_DIR}/eval_all_checkpoints.sh"

echo ""
echo "========== Compare =========="
echo "  PPO v2 before resume : checkpoint_489 in ${EVAL_ROOT}/all_checkpoints_summary.jsonl"
echo "  PPO v2 after resume  : see latest checkpoints in same summary file"
