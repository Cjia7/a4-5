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

"${PYTHON_BIN}" a5/count_tokens_reflexion.py \
  --records_path "${RECORDS_PATH:-a5/outputs/eval_reflexion/mbpp_reflexion_records.jsonl}" \
  --model_path "${MODEL_PATH:-rl/outputs/train_lora_ppo_full/checkpoint-1304}" \
  --output_path "${OUTPUT_PATH:-a5/outputs/eval_reflexion/token_cost.json}" \
  --max_retries "${MAX_RETRIES:-2}" \
  --input_price_per_1m "${INPUT_PRICE_PER_1M:-0}" \
  --output_price_per_1m "${OUTPUT_PRICE_PER_1M:-0}" \
  ${GREEDY_RECORDS_PATH:+--greedy_records_path "${GREEDY_RECORDS_PATH}"} \
  "$@"
