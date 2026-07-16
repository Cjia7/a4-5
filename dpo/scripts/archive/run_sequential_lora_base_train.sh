#!/usr/bin/env bash
# Sequential LoRA DPO training (base model):
#   1. train_lora_orpo_base.yaml
#   2. train_lora_simpo_base.yaml
#
# Jobs run one after another (not in parallel) to fit limited GPU resources.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DPO_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
TRAIN_SCRIPT="${SCRIPTS_DIR}/train.sh"

PYTHON_BIN="${PYTHON_BIN:-/opt/conda/envs/cjqsft/bin/python3}"
GPU_ID="${GPU_ID:-0}"

CONFIGS=(
  "dpo/configs/train_lora_orpo_base.yaml"
  "dpo/configs/train_lora_simpo_base.yaml"
)

TOTAL=${#CONFIGS[@]}
START_TIME=$(date +%s)

echo ""
echo "========================================"
echo "  Sequential LoRA DPO Training (Base)"
echo "  Total jobs: ${TOTAL}"
echo "  GPU: ${GPU_ID}"
echo "========================================"

for i in "${!CONFIGS[@]}"; do
  CONFIG="${CONFIGS[$i]}"
  JOB_NUM=$((i + 1))
  CONFIG_BASENAME=$(basename "${CONFIG}" .yaml)

  echo ""
  echo "========================================"
  echo "  Job ${JOB_NUM}/${TOTAL}: ${CONFIG_BASENAME}"
  echo "  Config: ${CONFIG}"
  echo "  Started: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "========================================"

  PYTHON_BIN="${PYTHON_BIN}" \
  GPU_ID="${GPU_ID}" \
  CONFIG="${CONFIG}" \
    bash "${TRAIN_SCRIPT}" "$@"

  echo "[Job ${JOB_NUM}] ✓ ${CONFIG_BASENAME} finished successfully."
done

ELAPSED=$(( $(date +%s) - START_TIME ))
HOURS=$(( ELAPSED / 3600 ))
MINUTES=$(( (ELAPSED % 3600) / 60 ))
SECONDS=$(( ELAPSED % 60 ))

echo ""
echo "========================================"
echo "  All ${TOTAL} base training jobs complete."
echo "  Total elapsed: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo "========================================"
echo "Logs: ${DPO_DIR}/log/"
echo "GPU:  ${DPO_DIR}/gpu/"
