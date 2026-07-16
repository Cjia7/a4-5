#!/usr/bin/env bash
# Wait for an existing sequential LoRA training run to finish, then start
# base-model training (orpo_base + simpo_base) sequentially.
#
# Usage:
#   # Auto-detect and wait for run_sequential_lora_train.sh (excluding self)
#   bash dpo/scripts/archive/run_followup_lora_base_train.sh
#
#   # Wait for a specific PID (e.g. the parent bash process)
#   bash dpo/scripts/archive/run_followup_lora_base_train.sh 3866724
#
#   # Run in background (recommended while current training is active)
#   nohup bash dpo/scripts/archive/run_followup_lora_base_train.sh > dpo/log/followup_lora_base.log 2>&1 &

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DPO_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
BASE_TRAIN_SCRIPT="${SCRIPT_DIR}/run_sequential_lora_base_train.sh"
LOG_DIR="${DPO_DIR}/log"

POLL_INTERVAL="${POLL_INTERVAL:-60}"
WAIT_PID="${1:-}"

mkdir -p "${LOG_DIR}"

find_sequential_pid() {
  pgrep -f "bash dpo/scripts/archive/run_sequential_lora_train.sh" 2>/dev/null \
    | grep -v "^$$\$" \
    | head -1 || true
}

wait_for_pid() {
  local pid="$1"
  local label="$2"

  if ! kill -0 "${pid}" 2>/dev/null; then
    echo "[followup] ${label} (PID ${pid}) is not running; continuing immediately."
    return 0
  fi

  echo "[followup] Waiting for ${label} (PID ${pid}) to finish ..."
  echo "[followup] Poll interval: ${POLL_INTERVAL}s"

  while kill -0 "${pid}" 2>/dev/null; do
    echo "[followup] Still running at $(date '+%Y-%m-%d %H:%M:%S') ..."
    sleep "${POLL_INTERVAL}"
  done

  echo "[followup] ${label} (PID ${pid}) has exited."
}

echo ""
echo "========================================"
echo "  Follow-up LoRA Base Training"
echo "  Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"

if [[ -n "${WAIT_PID}" ]]; then
  wait_for_pid "${WAIT_PID}" "specified process"
else
  DETECTED_PID="$(find_sequential_pid)"
  if [[ -z "${DETECTED_PID}" ]]; then
    echo "[followup] No run_sequential_lora_train.sh process found."
    echo "[followup] Starting base training immediately."
  else
    wait_for_pid "${DETECTED_PID}" "run_sequential_lora_train.sh"
  fi
fi

echo ""
echo "[followup] Previous training finished. Starting base configs ..."
echo ""

bash "${BASE_TRAIN_SCRIPT}" "${@:2}"

echo ""
echo "[followup] All follow-up jobs complete at $(date '+%Y-%m-%d %H:%M:%S')."
