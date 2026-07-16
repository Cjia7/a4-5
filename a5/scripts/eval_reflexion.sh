#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A5_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${A5_DIR}/.." && pwd)"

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

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[eval_reflexion] GPU status before launch:"
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
  echo "[eval_reflexion] Tip: do not run eval_sc/eval_bon/reflexion or training on the same GPU concurrently."
  echo "[eval_reflexion] Full MBPP test (~257 tasks, max_retries=${MAX_RETRIES:-2}) typically takes ~50-60 minutes."
fi

"${PYTHON_BIN}" a5/mbpp_eval_reflexion.py \
  --config "${MBPP_CONFIG:-sanitized}" \
  --split "${MBPP_SPLIT:-test}" \
  --prompt_mode "${PROMPT_MODE:-zero_shot}" \
  --model_path "${MODEL_PATH:-rl/outputs/train_lora_ppo_full/checkpoint-1304}" \
  --output_dir "${OUTPUT_DIR:-a5/outputs/eval_reflexion}" \
  --batch_size "${BATCH_SIZE:-4}" \
  --max_new_tokens "${MAX_NEW_TOKENS:-512}" \
  --max_reflection_tokens "${MAX_REFLECTION_TOKENS:-256}" \
  --max_retries "${MAX_RETRIES:-2}" \
  --temperature "${TEMPERATURE:-0.7}" \
  --top_p "${TOP_P:-0.95}" \
  --reflection_mode "${REFLECTION_MODE:-llm}" \
  --max_failed_tests "${MAX_FAILED_TESTS:-3}" \
  --max_feedback_chars "${MAX_FEEDBACK_CHARS:-2400}" \
  --input_price_per_1m "${INPUT_PRICE_PER_1M:-0}" \
  --output_price_per_1m "${OUTPUT_PRICE_PER_1M:-0}" \
  ${RUN_GREEDY_BASELINE:+--run_greedy_baseline} \
  "$@"
