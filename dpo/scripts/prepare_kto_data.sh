#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DPO_INPUT="${DPO_INPUT:-dpo/data/code_dpo_train.json}"
OUTPUT_DIR="${OUTPUT_DIR:-dpo/data}"

cd "${PROJECT_ROOT}"

"${PYTHON_BIN}" "dpo/scripts/prepare_kto_data.py" \
  --dpo_input "${DPO_INPUT}" \
  --output_dir "${OUTPUT_DIR}" \
  "$@"
