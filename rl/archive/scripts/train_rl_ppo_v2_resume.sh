#!/usr/bin/env bash
# 从 PPO v2 最新 checkpoint 继续训练更多轮次。
#
# 默认从 checkpoint-489 再训 3 个 epoch（489 -> 978 step），超参与 v2 一致。
#
# 用法:
#   GPU_ID=0 bash rl/scripts/train_rl_ppo_v2_resume.sh
#
# 自定义续训轮数:
#   ADDITIONAL_EPOCHS=5 GPU_ID=0 bash rl/scripts/train_rl_ppo_v2_resume.sh
#
# 指定其他 checkpoint:
#   RESUME_FROM=rl/outputs/train_lora_ppo_v2/checkpoint-450 ADDITIONAL_EPOCHS=2 GPU_ID=0 bash rl/scripts/train_rl_ppo_v2_resume.sh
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
RESUME_FROM="${RESUME_FROM:-${OUTPUT_DIR}/checkpoint-489}"
TRAIN_LOG="${LOG_DIR}/train_lora_ppo_v2_resume.log"
GPU_LOG="${GPU_DIR}/train_lora_ppo_v2_resume.csv"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

cd "${PROJECT_ROOT}"

if [[ ! -d "${RESUME_FROM}" ]]; then
  echo "Resume checkpoint not found: ${RESUME_FROM}" >&2
  exit 1
fi

# 从 checkpoint-N 解析起始 step
START_STEP="${START_STEP:-}"
if [[ -z "${START_STEP}" ]]; then
  START_STEP="$(basename "${RESUME_FROM}")"
  START_STEP="${START_STEP#checkpoint-}"
fi
if [[ ! "${START_STEP}" =~ ^[0-9]+$ ]]; then
  echo "Could not infer start step from ${RESUME_FROM}. Set START_STEP explicitly." >&2
  exit 1
fi

STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-163}"
ADDITIONAL_EPOCHS="${ADDITIONAL_EPOCHS:-3}"
ADDITIONAL_STEPS=$(( ADDITIONAL_EPOCHS * STEPS_PER_EPOCH ))
MAX_STEPS=$(( START_STEP + ADDITIONAL_STEPS ))

REWARD_HOST="${REWARD_HOST:-127.0.0.1}"
REWARD_PORT="${REWARD_PORT:-8765}"
if ! curl -sf "http://${REWARD_HOST}:${REWARD_PORT}/health" >/dev/null 2>&1; then
  echo "Starting reward server..."
  bash "${SCRIPT_DIR}/start_reward_server.sh"
else
  echo "Reward server already running on http://${REWARD_HOST}:${REWARD_PORT}"
fi

MODEL_PATH="${MODEL_PATH:-sft/outputs_cgh/qwen15_sft_with_signature}"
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

echo "============================================================"
echo " PPO v2 Resume Training"
echo "  output            : ${OUTPUT_DIR}"
echo "  resume_from       : ${RESUME_FROM}"
echo "  start_step        : ${START_STEP}"
echo "  additional_epochs : ${ADDITIONAL_EPOCHS}  (+${ADDITIONAL_STEPS} steps)"
echo "  max_steps         : ${MAX_STEPS}"
echo "  lr                : ${LEARNING_RATE}"
echo "  kl_coef           : ${KL_COEF}"
echo "  temperature       : ${TEMPERATURE}"
echo "  log               : ${TRAIN_LOG}"
echo "============================================================"

"${PYTHON_BIN}" rl/scripts/train_ppo.py \
  --model_path "${MODEL_PATH}" \
  --data_path "${RL_DIR}/data/code_rl_train.json" \
  --output_dir "${OUTPUT_DIR}" \
  --reward_url "http://${REWARD_HOST}:${REWARD_PORT}/v1/reward" \
  --max_steps "${MAX_STEPS}" \
  --start_step "${START_STEP}" \
  --resume_from_checkpoint "${RESUME_FROM}" \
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
  "$@" 2>&1 | tee -a "${TRAIN_LOG}"

echo ""
echo "Resume training finished. New checkpoints: checkpoint-$(( START_STEP + SAVE_STEPS )) ... checkpoint-${MAX_STEPS}"
echo "Evaluate new checkpoints with:"
echo "  TRAIN_OUTPUT_DIR=${OUTPUT_DIR} EVAL_ROOT=rl/outputs/eval_lora_ppo_v2 GPU_ID=${GPU_ID} bash rl/scripts/eval_all_checkpoints.sh"
echo "Or run train + eval:"
echo "  GPU_ID=${GPU_ID} bash rl/scripts/train_and_eval_ppo_v2_resume.sh"
