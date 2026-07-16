#!/usr/bin/env bash
# Re-run Best-of-N scoring/reranking from saved samples (skip model generation).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export SKIP_GENERATION=1
SAMPLES_PATH="${SAMPLES_PATH:-a5/outputs/eval_bon/mbpp_samples.jsonl}"

exec bash "${SCRIPT_DIR}/eval_bon.sh" \
  --skip_generation \
  --samples_path "${SAMPLES_PATH}" \
  "$@"
