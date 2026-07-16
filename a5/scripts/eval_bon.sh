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

"${PYTHON_BIN}" a5/mbpp_eval_bon.py \
  --config "${MBPP_CONFIG:-sanitized}" \
  --split "${MBPP_SPLIT:-test}" \
  --prompt_mode "${PROMPT_MODE:-zero_shot}" \
  --model_path "${MODEL_PATH:-rl/outputs/train_lora_ppo_v2/checkpoint-489}" \
  --output_dir "${OUTPUT_DIR:-a5/outputs/eval_bon_v2}" \
  --batch_size "${BATCH_SIZE:-4}" \
  --max_new_tokens "${MAX_NEW_TOKENS:-512}" \
  --num_samples "${NUM_SAMPLES:-8}" \
  --temperature "${TEMPERATURE:-0.7}" \
  --top_p "${TOP_P:-0.95}" \
  --rerank_strategy "${RERANK_STRATEGY:-lexicographic}" \
  --weight_format "${WEIGHT_FORMAT:-0.10}" \
  --weight_syntax "${WEIGHT_SYNTAX:-0.15}" \
  --weight_func_name "${WEIGHT_FUNC_NAME:-0.15}" \
  --weight_tests "${WEIGHT_TESTS:-0.60}" \
  --input_price_per_1m "${INPUT_PRICE_PER_1M:-0}" \
  --output_price_per_1m "${OUTPUT_PRICE_PER_1M:-0}" \
  ${RUN_GREEDY_BASELINE:+--run_greedy_baseline} \
  "$@"
