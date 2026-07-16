#!/usr/bin/env bash
# 正式 GRPO 训练：约 10 epoch（163 条 MBPP 数据 ≈ 1630 step）
#
# 用法:
#   GPU_ID=0 bash rl/scripts/train_rl_grpo_full.sh
#
# 可选覆盖:
#   NUM_EPOCHS=10 NUM_GENERATIONS=4 LEARNING_RATE=5e-6 GPU_ID=0 bash rl/scripts/train_rl_grpo_full.sh
#   RESUME_FROM=rl/outputs/train_lora_grpo_full/checkpoint-800 GPU_ID=0 bash rl/scripts/train_rl_grpo_full.sh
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

OUTPUT_DIR="${OUTPUT_DIR:-rl/outputs/train_lora_grpo_full}"
TRAIN_LOG="${LOG_DIR}/train_lora_grpo_full.log"
GPU_LOG="${GPU_DIR}/train_lora_grpo_full.csv"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

cd "${PROJECT_ROOT}"

# ---------- 数据 & reward server ----------
if [[ ! -f "${RL_DIR}/data/code_rl_meta.json" ]]; then
  echo "[1/2] Preparing RL data..."
  "${PYTHON_BIN}" rl/scripts/prepare_rl_data.py
fi

REWARD_HOST="${REWARD_HOST:-127.0.0.1}"
REWARD_PORT="${REWARD_PORT:-8765}"
if ! curl -sf "http://${REWARD_HOST}:${REWARD_PORT}/health" >/dev/null 2>&1; then
  echo "[1/2] Starting reward server..."
  bash "${SCRIPT_DIR}/start_reward_server.sh"
fi

# ---------- 推荐超参（针对 0.5B + 163 条 MBPP RL 数据）----------
MODEL_PATH="${MODEL_PATH:-sft/outputs_cgh/qwen15_sft_with_signature}"
NUM_EPOCHS="${NUM_EPOCHS:-10}"          # 10 遍数据 ≈ 1630 step
BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"   # 每组采样数，显存紧张可改为 2
GRPO_EPOCHS="${GRPO_EPOCHS:-2}"
LEARNING_RATE="${LEARNING_RATE:-5e-6}"
KL_COEF="${KL_COEF:-0.04}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
SAVE_STEPS="${SAVE_STEPS:-163}"         # 约每 1 epoch 存一次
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
echo " GRPO Full Training"
echo "  output          : ${OUTPUT_DIR}"
echo "  num_epochs      : ${NUM_EPOCHS}  (~$(( NUM_EPOCHS * 163 )) steps)"
echo "  num_generations : ${NUM_GENERATIONS}"
echo "  lr              : ${LEARNING_RATE}"
echo "  log             : ${TRAIN_LOG}"
echo "============================================================"

"${PYTHON_BIN}" rl/scripts/train_grpo.py \
  --model_path "${MODEL_PATH}" \
  --data_path "${RL_DIR}/data/code_rl_train.json" \
  --output_dir "${OUTPUT_DIR}" \
  --reward_url "http://${REWARD_HOST}:${REWARD_PORT}/v1/reward" \
  --num_epochs "${NUM_EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --num_generations "${NUM_GENERATIONS}" \
  --grpo_epochs "${GRPO_EPOCHS}" \
  --learning_rate "${LEARNING_RATE}" \
  --save_steps "${SAVE_STEPS}" \
  --logging_steps "${LOGGING_STEPS}" \
  --kl_coef "${KL_COEF}" \
  --max_new_tokens "${MAX_NEW_TOKENS}" \
  --seed "${SEED}" \
  "${RESUME_ARGS[@]}" \
  "$@" 2>&1 | tee "${TRAIN_LOG}"

echo ""
echo "Training finished. Evaluate with:"
echo "  RL_MODEL_PATH=${OUTPUT_DIR} GPU_ID=${GPU_ID} bash rl/scripts/eval.sh"
echo "Or run full pipeline:"
echo "  GPU_ID=${GPU_ID} bash rl/scripts/train_and_eval_grpo_full.sh"
