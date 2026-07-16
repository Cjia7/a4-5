#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# 连续运行 SimPO 和 ORPO 训练脚本
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DPO_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"
LLAMA_FACTORY_DIR="${LLAMA_FACTORY_DIR:-${PROJECT_ROOT}/LlamaFactory}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
GPU_ID="${GPU_ID:-0}"

# 创建日志目录
LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

# 生成时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# SimPO 配置
SIMPO_CONFIG="dpo/configs/qwen15_code_lora_simpo.yaml"
SIMPO_OUTPUT_DIR="./dpo/outputs/train_lora_simpo"

# ORPO 配置
ORPO_CONFIG="dpo/configs/qwen15_code_lora_orpo.yaml"
ORPO_OUTPUT_DIR="./dpo/outputs/train_lora_orpo"

# SimPO 日志文件
SIMPO_LOG="${LOG_DIR}/simpo_train_${TIMESTAMP}.log"
# ORPO 日志文件
ORPO_LOG="${LOG_DIR}/orpo_train_${TIMESTAMP}.log"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"
export PYTHONPATH="${LLAMA_FACTORY_DIR}/src:${PYTHONPATH:-}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

cd "${PROJECT_ROOT}"

echo "=============================================="
echo "开始 SimPO 训练"
echo "配置文件: ${SIMPO_CONFIG}"
echo "输出目录: ${SIMPO_OUTPUT_DIR}"
echo "日志文件: ${SIMPO_LOG}"
echo "=============================================="

# 运行 SimPO 训练
"${PYTHON_BIN}" -c "import torch; print('project_root=', '${PROJECT_ROOT}'); print('CUDA_VISIBLE_DEVICES=', '${CUDA_VISIBLE_DEVICES}'); print('torch.cuda.is_available()=', torch.cuda.is_available()); print('visible_device_count=', torch.cuda.device_count()); print('device0=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
"${PYTHON_BIN}" -m llamafactory.cli train "${SIMPO_CONFIG}" output_dir="${SIMPO_OUTPUT_DIR}" 2>&1 | tee "${SIMPO_LOG}"

echo ""
echo "=============================================="
echo "SimPO 训练完成!"
echo "=============================================="
echo ""

# 等待一段时间，确保文件写入完成
sleep 2

echo "=============================================="
echo "开始 ORPO 训练"
echo "配置文件: ${ORPO_CONFIG}"
echo "输出目录: ${ORPO_OUTPUT_DIR}"
echo "日志文件: ${ORPO_LOG}"
echo "=============================================="

# 运行 ORPO 训练
"${PYTHON_BIN}" -c "import torch; print('project_root=', '${PROJECT_ROOT}'); print('CUDA_VISIBLE_DEVICES=', '${CUDA_VISIBLE_DEVICES}'); print('torch.cuda.is_available()=', torch.cuda.is_available()); print('visible_device_count=', torch.cuda.device_count()); print('device0=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
"${PYTHON_BIN}" -m llamafactory.cli train "${ORPO_CONFIG}" output_dir="${ORPO_OUTPUT_DIR}" 2>&1 | tee "${ORPO_LOG}"

echo ""
echo "=============================================="
echo "ORPO 训练完成!"
echo "所有训练任务已结束"
echo "=============================================="
echo ""
echo "日志文件:"
echo "  SimPO: ${SIMPO_LOG}"
echo "  ORPO:  ${ORPO_LOG}"
echo ""
echo "输出目录:"
echo "  SimPO: ${PROJECT_ROOT}/${SIMPO_OUTPUT_DIR}"
echo "  ORPO:  ${PROJECT_ROOT}/${ORPO_OUTPUT_DIR}"
