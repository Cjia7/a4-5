#!/usr/bin/env bash
# Re-run aggregation from saved Reflexion records (skip model generation).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export SKIP_GENERATION=1
RECORDS_PATH="${RECORDS_PATH:-a5/outputs/eval_reflexion/mbpp_reflexion_records.jsonl}"

exec bash "${SCRIPT_DIR}/eval_reflexion.sh" \
  --skip_generation \
  --records_path "${RECORDS_PATH}" \
  "$@"
