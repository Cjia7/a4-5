#!/usr/bin/env bash
# GRPO 快速调试训练（默认 100 step）
#
# 用法:
#   GPU_ID=0 bash rl/scripts/train_rl_grpo.sh
#
# 可选覆盖:
#   MAX_STEPS=20 NUM_GENERATIONS=2 GPU_ID=0 bash rl/scripts/train_rl_grpo.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${RL_DIR}/.." && pwd)"

DEFAULT_PYTHON="/opt/conda/envs/cjqsft/bin/python"
if [[ -x "${DEFAULT_PYTHON}" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

GPU_ID="${GPU_ID:-0}"
LOG_DIR="${RL_DIR}/log"
GPU_DIR="${RL_DIR}/gpu"
mkdir -p "${LOG_DIR}" "${GPU_DIR}"

TRAIN_LOG="${LOG_DIR}/train_lora_grpo.log"
GPU_LOG="${GPU_DIR}/train_lora_grpo.csv"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

cd "${PROJECT_ROOT}"

if [[ ! -f "${RL_DIR}/data/code_rl_meta.json" ]]; then
  echo "Preparing RL data..."
  "${PYTHON_BIN}" rl/scripts/prepare_rl_data.py
fi

REWARD_HOST="${REWARD_HOST:-127.0.0.1}"
REWARD_PORT="${REWARD_PORT:-8765}"
if ! curl -sf "http://${REWARD_HOST}:${REWARD_PORT}/health" >/dev/null 2>&1; then
  echo "Reward server not running. Starting it..."
  bash "${SCRIPT_DIR}/start_reward_server.sh"
fi

MONITOR_SCRIPT="${PROJECT_ROOT}/dpo/scripts/monitor_gpu_memory.sh"
if [[ -f "${MONITOR_SCRIPT}" ]]; then
  bash "${MONITOR_SCRIPT}" "${GPU_LOG}" 5 &
  MONITOR_PID=$!
  cleanup() {
    kill "${MONITOR_PID}" 2>/dev/null || true
    wait "${MONITOR_PID}" 2>/dev/null || true
  }
  trap cleanup EXIT
fi

MODEL_PATH="${MODEL_PATH:-sft/outputs_cgh/qwen15_sft_with_signature}"
OUTPUT_DIR="${OUTPUT_DIR:-rl/outputs/train_lora_grpo}"
MAX_STEPS="${MAX_STEPS:-100}"
BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
SAVE_STEPS="${SAVE_STEPS:-50}"

echo "Training log: ${TRAIN_LOG}"
echo "Using standalone GRPO trainer (fp16 LoRA, no value head)."

"${PYTHON_BIN}" rl/scripts/train_grpo.py \
  --model_path "${MODEL_PATH}" \
  --data_path "${RL_DIR}/data/code_rl_train.json" \
  --output_dir "${OUTPUT_DIR}" \
  --reward_url "http://${REWARD_HOST}:${REWARD_PORT}/v1/reward" \
  --max_steps "${MAX_STEPS}" \
  --batch_size "${BATCH_SIZE}" \
  --num_generations "${NUM_GENERATIONS}" \
  --learning_rate "${LEARNING_RATE}" \
  --save_steps "${SAVE_STEPS}" \
  "$@" 2>&1 | tee "${TRAIN_LOG}"

echo ""
echo "Training finished. Evaluate with:"
echo "  RL_MODEL_PATH=${OUTPUT_DIR} GPU_ID=${GPU_ID} bash rl/scripts/eval.sh"
