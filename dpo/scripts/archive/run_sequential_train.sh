#!/usr/bin/env bash
# Sequential DPO training runner:
#   1. train_full_dpo_with.yaml  → log + GPU CSV
#   2. train_full_dpo.yaml       → log + GPU CSV
#
# Both GPU monitor scripts run in the background while training is active.
# They are stopped as soon as the training process exits.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DPO_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"

LOG_DIR="/root/siton-tmp/assignment_A/dpo/log"
GPU_DIR="/root/siton-tmp/assignment_A/dpo/gpu"
TRAIN_SCRIPT="${SCRIPTS_DIR}/train.sh"
MONITOR_SCRIPT="${SCRIPTS_DIR}/monitor_gpu_memory.sh"

# Explicitly use the cjqsft conda env Python so that all dependencies
# (sentencepiece, torch, transformers, etc.) are resolved from cjqsft.
PYTHON_BIN="${PYTHON_BIN:-/opt/conda/envs/cjqsft/bin/python3}"

mkdir -p "${LOG_DIR}" "${GPU_DIR}"

# ── shared PID tracker ──────────────────────────────────────────────────────
MONITOR_PID=""

cleanup() {
  if [[ -n "${MONITOR_PID}" ]] && kill -0 "${MONITOR_PID}" 2>/dev/null; then
    echo "[cleanup] stopping GPU monitor (PID ${MONITOR_PID}) ..."
    kill -TERM "${MONITOR_PID}" 2>/dev/null || true
    wait "${MONITOR_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

start_monitor() {
  local out="$1"
  local label="$2"
  echo "[${label}] Starting GPU monitor → ${out}"
  bash "${MONITOR_SCRIPT}" "${out}" 5 &
  MONITOR_PID=$!
  echo "[${label}] GPU monitor running (PID ${MONITOR_PID})"
}

wait_training() {
  local label="$1"
  local pid="$2"
  echo "[${label}] Waiting for training (PID ${pid}) to finish ..."
  if wait "${pid}"; then
    echo "[${label}] ✓ Training finished successfully."
  else
    echo "[${label}] ✗ Training failed (exit $?)."
    exit 1
  fi
}

# ── Job 1: train_full_dpo_with ─────────────────────────────────────────────
echo ""
echo "========================================"
echo "  Job 1: train_full_dpo_with.yaml"
echo "========================================"

TS1=$(date +%Y%m%d_%H%M%S)
LOG1="${LOG_DIR}/train_full_dpo_with_${TS1}.log"
GPU1="${GPU_DIR}/train_full_dpo_with_${TS1}.csv"

start_monitor "${GPU1}" "Job1"

PYTHON_BIN="${PYTHON_BIN}" \
CONFIG="${DPO_DIR}/configs/train_full_dpo_with.yaml" \
  bash "${TRAIN_SCRIPT}" 2>&1 | tee "${LOG1}" &

wait_training "Job1" $!

echo "[Job1] Training log: ${LOG1}"
echo "[Job1] GPU log:      ${GPU1}"

# Wait for monitor to flush final samples before killing
sleep 6
if kill -0 "${MONITOR_PID}" 2>/dev/null; then
  kill -TERM "${MONITOR_PID}" 2>/dev/null || true
  wait "${MONITOR_PID}" 2>/dev/null || true
fi
MONITOR_PID=""
echo "[Job1] GPU monitor stopped."

# ── Job 2: train_full_dpo ──────────────────────────────────────────────────
echo ""
echo "========================================"
echo "  Job 2: train_full_dpo.yaml"
echo "========================================"

TS2=$(date +%Y%m%d_%H%M%S)
LOG2="${LOG_DIR}/train_full_dpo_${TS2}.log"
GPU2="${GPU_DIR}/train_full_dpo_${TS2}.csv"

start_monitor "${GPU2}" "Job2"

PYTHON_BIN="${PYTHON_BIN}" \
CONFIG="${DPO_DIR}/configs/train_full_dpo.yaml" \
  bash "${TRAIN_SCRIPT}" 2>&1 | tee "${LOG2}" &

wait_training "Job2" $!

echo "[Job2] Training log: ${LOG2}"
echo "[Job2] GPU log:      ${GPU2}"

sleep 6
if kill -0 "${MONITOR_PID}" 2>/dev/null; then
  kill -TERM "${MONITOR_PID}" 2>/dev/null || true
  wait "${MONITOR_PID}" 2>/dev/null || true
fi
MONITOR_PID=""

echo ""
echo "========================================"
echo "  All jobs complete."
echo "========================================"
echo "Logs: ${LOG_DIR}"
echo "GPU:  ${GPU_DIR}"
