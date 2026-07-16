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

cd "${PROJECT_ROOT}"

"${PYTHON_BIN}" a5/count_tokens.py \
  --method "${METHOD:-bon}" \
  --samples_path "${SAMPLES_PATH:-a5/outputs/eval_bon/mbpp_samples.jsonl}" \
  --model_path "${MODEL_PATH:-rl/outputs/train_lora_ppo_full/checkpoint-1304}" \
  --output_path "${OUTPUT_PATH:-a5/outputs/eval_bon/token_cost.json}" \
  --selected_cases_path "${SELECTED_CASES_PATH:-a5/outputs/eval_bon/mbpp_cases_bon.jsonl}" \
  --input_price_per_1m "${INPUT_PRICE_PER_1M:-0}" \
  --output_price_per_1m "${OUTPUT_PRICE_PER_1M:-0}" \
  ${GREEDY_SAMPLES_PATH:+--greedy_samples_path "${GREEDY_SAMPLES_PATH}"} \
  "$@"
