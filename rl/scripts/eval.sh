#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

DEFAULT_PYTHON="/opt/conda/envs/cjqsft/bin/python"
if [[ -x "${DEFAULT_PYTHON}" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

GPU_ID="${GPU_ID:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

cd "${PROJECT_ROOT}"

RL_MODEL_PATH="${RL_MODEL_PATH:-rl/outputs/train_lora_ppo}"
resolve_rl_model_path() {
  local path="$1"
  if [[ -f "${path}/adapter_config.json" || -f "${path}/config.json" ]]; then
    echo "${path}"
    return
  fi
  local latest=""
  latest="$(ls -d "${path}"/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)"
  if [[ -n "${latest}" && -f "${latest}/adapter_config.json" ]]; then
    echo "${latest}"
    return
  fi
  echo "${path}"
}

RESOLVED_MODEL_PATH="$(resolve_rl_model_path "${RL_MODEL_PATH}")"
if [[ "${RESOLVED_MODEL_PATH}" != "${RL_MODEL_PATH}" ]]; then
  echo "Resolved RL model path: ${RL_MODEL_PATH} -> ${RESOLVED_MODEL_PATH}"
fi

"${PYTHON_BIN}" dpo/scripts/mbpp_eval_dpo.py \
  --config "${MBPP_CONFIG:-sanitized}" \
  --split "${MBPP_SPLIT:-test}" \
  --prompt_mode "${PROMPT_MODE:-zero_shot}" \
  --model_path "${RESOLVED_MODEL_PATH}" \
  --output_dir "${OUTPUT_DIR:-rl/outputs/eval_lora_ppo}" \
  --batch_size "${BATCH_SIZE:-8}" \
  --max_new_tokens "${MAX_NEW_TOKENS:-512}" \
  "$@"
