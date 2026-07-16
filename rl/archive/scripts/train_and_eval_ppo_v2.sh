#!/usr/bin/env bash
# 一键：PPO v2 训练 + 全部 checkpoint MBPP 评测 + 最优 checkpoint 汇总
#
# 用法:
#   GPU_ID=0 bash rl/scripts/train_and_eval_ppo_v2.sh
#
# 若已有训练结果，只评估:
#   SKIP_TRAIN=1 GPU_ID=0 bash rl/scripts/train_and_eval_ppo_v2.sh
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
  echo "========== Phase 1: PPO v2 Training =========="
  GPU_ID="${GPU_ID}" OUTPUT_DIR="${OUTPUT_DIR}" bash "${SCRIPT_DIR}/train_rl_ppo_v2.sh"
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
echo "========== Compare with baselines =========="
echo "  SFT with signature : dpo/outputs/with/eval_sft/mbpp_metrics.json"
echo "  PPO v1 best        : rl/outputs/eval_lora_ppo_full/all_checkpoints_summary.jsonl"
echo "  PPO v2 summary     : ${EVAL_ROOT}/all_checkpoints_summary.jsonl"
