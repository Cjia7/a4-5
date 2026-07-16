#!/usr/bin/env bash
# PPO v2: shorter training, stronger KL, lower rollout temperature, test-heavy reward.
#
# 用法:
#   GPU_ID=0 bash rl/scripts/train_rl_ppo_v2.sh
#
# 可选覆盖:
#   NUM_EPOCHS=3 LEARNING_RATE=3e-6 GPU_ID=0 bash rl/scripts/train_rl_ppo_v2.sh
#   RESUME_FROM=rl/outputs/train_lora_ppo_v2/checkpoint-100 GPU_ID=0 bash rl/scripts/train_rl_ppo_v2.sh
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

OUTPUT_DIR="${OUTPUT_DIR:-rl/outputs/train_lora_ppo_v2}"
TRAIN_LOG="${LOG_DIR}/train_lora_ppo_v2.log"
GPU_LOG="${GPU_DIR}/train_lora_ppo_v2.csv"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

cd "${PROJECT_ROOT}"

echo "[1/3] Preparing RL data (task_id stored separately, no visible [RL_TASK_ID] marker)..."
"${PYTHON_BIN}" rl/scripts/prepare_rl_data.py

REWARD_HOST="${REWARD_HOST:-127.0.0.1}"
REWARD_PORT="${REWARD_PORT:-8765}"
if ! curl -sf "http://${REWARD_HOST}:${REWARD_PORT}/health" >/dev/null 2>&1; then
  echo "[2/3] Starting reward server..."
  bash "${SCRIPT_DIR}/start_reward_server.sh"
else
  echo "[2/3] Reward server already running on http://${REWARD_HOST}:${REWARD_PORT}"
fi

MODEL_PATH="${MODEL_PATH:-sft/outputs_cgh/qwen15_sft_with_signature}"
NUM_EPOCHS="${NUM_EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LEARNING_RATE="${LEARNING_RATE:-3e-6}"
PPO_EPOCHS="${PPO_EPOCHS:-2}"
KL_COEF="${KL_COEF:-0.10}"
TEMPERATURE="${TEMPERATURE:-0.2}"
TOP_P="${TOP_P:-0.95}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
SAVE_STEPS="${SAVE_STEPS:-50}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
SEED="${SEED:-42}"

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

RESUME_ARGS=()
if [[ -n "${RESUME_FROM:-}" ]]; then
  RESUME_ARGS=(--resume_from_checkpoint "${RESUME_FROM}")
  echo "Resuming from ${RESUME_FROM}"
fi

echo "============================================================"
echo " PPO v2 Training"
echo "  output      : ${OUTPUT_DIR}"
echo "  num_epochs  : ${NUM_EPOCHS}  (~$(( NUM_EPOCHS * 163 )) steps)"
echo "  lr          : ${LEARNING_RATE}"
echo "  kl_coef     : ${KL_COEF}"
echo "  temperature : ${TEMPERATURE}"
echo "  ppo_epochs  : ${PPO_EPOCHS}"
echo "  log         : ${TRAIN_LOG}"
echo "============================================================"

"${PYTHON_BIN}" rl/scripts/train_ppo.py \
  --model_path "${MODEL_PATH}" \
  --data_path "${RL_DIR}/data/code_rl_train.json" \
  --output_dir "${OUTPUT_DIR}" \
  --reward_url "http://${REWARD_HOST}:${REWARD_PORT}/v1/reward" \
  --num_epochs "${NUM_EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --learning_rate "${LEARNING_RATE}" \
  --save_steps "${SAVE_STEPS}" \
  --logging_steps "${LOGGING_STEPS}" \
  --ppo_epochs "${PPO_EPOCHS}" \
  --kl_coef "${KL_COEF}" \
  --temperature "${TEMPERATURE}" \
  --top_p "${TOP_P}" \
  --max_new_tokens "${MAX_NEW_TOKENS}" \
  --seed "${SEED}" \
  "${RESUME_ARGS[@]}" \
  "$@" 2>&1 | tee "${TRAIN_LOG}"

echo ""
echo "Training finished. Evaluate all checkpoints with:"
echo "  TRAIN_OUTPUT_DIR=${OUTPUT_DIR} EVAL_ROOT=rl/outputs/eval_lora_ppo_v2 GPU_ID=${GPU_ID} bash rl/scripts/eval_all_checkpoints.sh"
echo "Or run the full pipeline:"
echo "  GPU_ID=${GPU_ID} bash rl/scripts/train_and_eval_ppo_v2.sh"
