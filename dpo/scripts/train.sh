#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"
LLAMA_FACTORY_DIR="${LLAMA_FACTORY_DIR:-${PROJECT_ROOT}/LlamaFactory}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CONFIG="${CONFIG:-dpo/configs/train_full_dpo_with.yaml}"
GPU_ID="${GPU_ID:-0}"

# Extract base name from config yaml file (without extension)
CONFIG_BASENAME=$(basename "${CONFIG}")
CONFIG_NAME="${CONFIG_BASENAME%.*}"

# Setup output directories
LOG_DIR="/root/siton-tmp/assignment_A/dpo/log"
GPU_DIR="/root/siton-tmp/assignment_A/dpo/gpu"
mkdir -p "${GPU_DIR}" "${LOG_DIR}"

GPU_LOG="${GPU_DIR}/${CONFIG_NAME}.csv"
TRAIN_LOG="${LOG_DIR}/${CONFIG_NAME}.log"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"
export PYTHONPATH="${LLAMA_FACTORY_DIR}/src:${PYTHONPATH:-}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

cd "${PROJECT_ROOT}"

# Start GPU monitoring in background
bash "${SCRIPT_DIR}/monitor_gpu_memory.sh" "${GPU_LOG}" 5 &
MONITOR_PID=$!

echo "Starting GPU monitoring (PID: ${MONITOR_PID}), log: ${GPU_LOG}"
echo "Training log: ${TRAIN_LOG}"

# Cleanup function to stop monitoring
cleanup() {
    echo "Stopping GPU monitoring (PID: ${MONITOR_PID})..."
    kill "${MONITOR_PID}" 2>/dev/null || true
    wait "${MONITOR_PID}" 2>/dev/null || true
}
trap cleanup EXIT

"${PYTHON_BIN}" -c "import torch; print('project_root=', '${PROJECT_ROOT}'); print('CUDA_VISIBLE_DEVICES=', '${CUDA_VISIBLE_DEVICES}'); print('torch.cuda.is_available()=', torch.cuda.is_available()); print('visible_device_count=', torch.cuda.device_count()); print('device0=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
"${PYTHON_BIN}" -m llamafactory.cli train "${CONFIG}" "${@}" 2>&1 | tee "${TRAIN_LOG}"


 