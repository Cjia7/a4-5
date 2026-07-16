#!/usr/bin/env bash
# Re-run aggregation/evaluation from saved samples (skip model generation).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export SKIP_GENERATION=1
SAMPLES_PATH="${SAMPLES_PATH:-a5/outputs/eval_sc/mbpp_samples.jsonl}"

exec bash "${SCRIPT_DIR}/eval_sc.sh" \
  --skip_generation \
  --samples_path "${SAMPLES_PATH}" \
  "$@"
