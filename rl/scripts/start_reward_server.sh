#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${RL_DIR}/.." && pwd)"

HOST="${REWARD_HOST:-127.0.0.1}"
PORT="${REWARD_PORT:-8765}"
META_PATH="${META_PATH:-${RL_DIR}/data/code_rl_meta.json}"
LOG_DIR="${RL_DIR}/log"
mkdir -p "${LOG_DIR}"

DEFAULT_PYTHON="/opt/conda/envs/cjqsft/bin/python"
if [[ -x "${DEFAULT_PYTHON}" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
cd "${PROJECT_ROOT}"

if command -v fuser >/dev/null 2>&1; then
  fuser -k "${PORT}/tcp" 2>/dev/null || true
  sleep 1
fi

if [[ -f "${LOG_DIR}/reward_server.pid" ]]; then
  OLD_PID="$(cat "${LOG_DIR}/reward_server.pid")"
  if kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "Stopping previous reward server (PID ${OLD_PID})..."
    kill "${OLD_PID}" 2>/dev/null || true
    sleep 1
  fi
fi

if [[ ! -f "${META_PATH}" ]]; then
  echo "Metadata not found at ${META_PATH}. Running data preparation..."
  "${PYTHON_BIN}" rl/scripts/prepare_rl_data.py
fi

LOG_FILE="${LOG_DIR}/reward_server.log"
echo "Starting code reward server on http://${HOST}:${PORT}"
echo "Log: ${LOG_FILE}"

nohup "${PYTHON_BIN}" rl/scripts/reward_server.py \
  --host "${HOST}" \
  --port "${PORT}" \
  --meta_path "${META_PATH}" \
  --verbose \
  > "${LOG_FILE}" 2>&1 &

echo $! > "${LOG_DIR}/reward_server.pid"
sleep 1
if curl -sf "http://${HOST}:${PORT}/health" >/dev/null; then
  echo "Reward server is healthy."
else
  echo "Warning: reward server health check failed. See ${LOG_FILE}"
fi
