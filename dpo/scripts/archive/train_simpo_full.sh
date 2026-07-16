#!/usr/bin/env bash
# 正式 SimPO 训练：定期保存 checkpoint，保留全部 checkpoint，记录训练 log 与 GPU 使用。
#
# 约 3 epoch × 1116 step/epoch ≈ 3348 step（8924 条偏好数据，有效 batch=8）。
# 默认每 400 step 存一次 checkpoint（可通过 SAVE_STEPS 覆盖）。
#
# 用法:
#   GPU_ID=0 bash dpo/scripts/archive/train_simpo_full.sh
#
# 自定义 checkpoint 间隔:
#   SAVE_STEPS=558 GPU_ID=0 bash dpo/scripts/archive/train_simpo_full.sh
#
# 从 checkpoint 恢复:
#   RESUME_FROM=dpo/outputs/train_lora_simpo_full/checkpoint-800 GPU_ID=0 bash dpo/scripts/archive/train_simpo_full.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DPO_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"
LLAMA_FACTORY_DIR="${LLAMA_FACTORY_DIR:-${PROJECT_ROOT}/LlamaFactory}"

DEFAULT_PYTHON="/opt/conda/envs/cjqsft/bin/python"
if [[ -x "${DEFAULT_PYTHON}" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

GPU_ID="${GPU_ID:-0}"
CONFIG="${CONFIG:-dpo/configs/train_lora_simpo_full.yaml}"
SAVE_STEPS="${SAVE_STEPS:-400}"
NUM_EPOCHS="${NUM_EPOCHS:-3.0}"
LEARNING_RATE="${LEARNING_RATE:-5.0e-6}"

LOG_DIR="${DPO_DIR}/log"
GPU_DIR="${DPO_DIR}/gpu"
mkdir -p "${LOG_DIR}" "${GPU_DIR}"

RUN_NAME="train_lora_simpo_full"
TRAIN_LOG="${LOG_DIR}/${RUN_NAME}.log"
GPU_LOG="${GPU_DIR}/${RUN_NAME}.csv"
RUNTIME_CONFIG="${LOG_DIR}/.${RUN_NAME}_runtime.yaml"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"
export PYTHONPATH="${LLAMA_FACTORY_DIR}/src:${PYTHONPATH:-}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

cd "${PROJECT_ROOT}"

# 生成运行时配置（允许环境变量覆盖 save_steps / num_epochs / lr / output_dir）
OUTPUT_DIR="${OUTPUT_DIR:-dpo/outputs/train_lora_simpo_full}"
RESUME_VALUE="${RESUME_FROM:-null}"
if [[ -n "${RESUME_FROM:-}" ]]; then
  RESUME_VALUE="${RESUME_FROM}"
fi

"${PYTHON_BIN}" - <<PY
from pathlib import Path
import yaml

src = Path("${CONFIG}")
data = yaml.safe_load(src.read_text())
data["save_steps"] = int("${SAVE_STEPS}")
data["num_train_epochs"] = float("${NUM_EPOCHS}")
data["learning_rate"] = float("${LEARNING_RATE}")
data["output_dir"] = "./${OUTPUT_DIR}"
if "${RESUME_VALUE}" != "null":
    data["resume_from_checkpoint"] = "${RESUME_VALUE}"
    data["overwrite_output_dir"] = False
else:
    data["resume_from_checkpoint"] = None
    data["overwrite_output_dir"] = True

out = Path("${RUNTIME_CONFIG}")
out.write_text(yaml.dump(data, allow_unicode=True, default_flow_style=False, sort_keys=False))
print(f"Runtime config written to {out}")
print(f"  output_dir   : {data['output_dir']}")
print(f"  save_steps   : {data['save_steps']}")
print(f"  num_epochs   : {data['num_train_epochs']}")
print(f"  learning_rate: {data['learning_rate']}")
print(f"  resume_from  : {data['resume_from_checkpoint']}")
PY

# GPU 监控
bash "${SCRIPTS_DIR}/monitor_gpu_memory.sh" "${GPU_LOG}" 5 &
MONITOR_PID=$!

cleanup() {
  kill "${MONITOR_PID}" 2>/dev/null || true
  wait "${MONITOR_PID}" 2>/dev/null || true
}
trap cleanup EXIT

EST_STEPS="$("${PYTHON_BIN}" - <<PY
epochs = float("${NUM_EPOCHS}")
# 8924 samples, effective batch = 1 * 8
steps_per_epoch = 8924 / 8
print(int(epochs * steps_per_epoch))
PY
)"

echo "============================================================"
echo " SimPO Full Training"
echo "  output          : ${OUTPUT_DIR}"
echo "  save_steps      : ${SAVE_STEPS}  (~${EST_STEPS} total steps)"
echo "  num_epochs      : ${NUM_EPOCHS}"
echo "  learning_rate   : ${LEARNING_RATE}"
echo "  train log       : ${TRAIN_LOG}"
echo "  gpu log         : ${GPU_LOG}"
echo "============================================================"

"${PYTHON_BIN}" -c "import torch; print('CUDA_VISIBLE_DEVICES=', '${CUDA_VISIBLE_DEVICES}'); print('torch.cuda.is_available()=', torch.cuda.is_available()); print('device0=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

"${PYTHON_BIN}" -m llamafactory.cli train "${RUNTIME_CONFIG}" "$@" 2>&1 | tee "${TRAIN_LOG}"

echo ""
echo "Training finished."
echo "  Checkpoints : ${OUTPUT_DIR}/checkpoint-*"
echo "  Train log   : ${TRAIN_LOG}"
echo "  GPU log     : ${GPU_LOG}"
echo ""
echo "Evaluate all checkpoints:"
echo "  GPU_ID=${GPU_ID} bash dpo/scripts/archive/eval_all_checkpoints_simpo_full.sh"
echo "Or train + eval:"
echo "  GPU_ID=${GPU_ID} bash dpo/scripts/archive/train_and_eval_simpo_full.sh"
