#!/usr/bin/env bash
# 正式训练（dpo_full / dpo_lora / kto / orpo）：定期保存 checkpoint，保留全部 checkpoint，
# 训练 log 与 GPU 使用率写入 dpo/log/full 与 dpo/gpu/full。
#
# 用法:
#   METHOD=dpo_lora GPU_ID=0 bash dpo/scripts/train_method_full.sh
#
# 自定义 checkpoint 间隔（默认每 400 step）:
#   METHOD=kto SAVE_STEPS=400 GPU_ID=0 bash dpo/scripts/train_method_full.sh
#
# 固定总步数（覆盖 num_train_epochs）:
#   METHOD=orpo MAX_STEPS=800 SAVE_STEPS=400 GPU_ID=0 bash dpo/scripts/train_method_full.sh
#
# 从 checkpoint 恢复:
#   METHOD=orpo RESUME_FROM=dpo/outputs/train_lora_orpo_full/checkpoint-800 GPU_ID=0 bash dpo/scripts/train_method_full.sh
#
# 支持的方法: dpo_full, dpo_lora, kto, orpo
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib_method_full.sh
source "${SCRIPT_DIR}/lib_method_full.sh"

DPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"
LLAMA_FACTORY_DIR="${LLAMA_FACTORY_DIR:-${PROJECT_ROOT}/LlamaFactory}"

DEFAULT_PYTHON="/opt/conda/envs/cjqsft/bin/python"
if [[ -x "${DEFAULT_PYTHON}" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

METHOD="${METHOD:?METHOD is required (dpo_full|dpo_lora|kto|orpo)}"
resolve_method "${METHOD}"

GPU_ID="${GPU_ID:-0}"
SAVE_STEPS="${SAVE_STEPS:-400}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-null}"
NUM_EPOCHS="${NUM_EPOCHS:-3.0}"
MAX_STEPS="${MAX_STEPS:-}"
LEARNING_RATE="${LEARNING_RATE:-5.0e-6}"

LOG_DIR="${DPO_DIR}/log/full"
GPU_DIR="${DPO_DIR}/gpu/full"
mkdir -p "${LOG_DIR}" "${GPU_DIR}"

TRAIN_LOG="${LOG_DIR}/${METHOD_RUN_NAME}.log"
GPU_LOG="${GPU_DIR}/${METHOD_RUN_NAME}.csv"
RUNTIME_CONFIG="${LOG_DIR}/.${METHOD_RUN_NAME}_runtime.yaml"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"
export PYTHONPATH="${LLAMA_FACTORY_DIR}/src:${PYTHONPATH:-}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

cd "${PROJECT_ROOT}"

# KTO 数据准备
if [[ "${METHOD}" == "kto" && ! -f "${DPO_DIR}/data/code_kto_train.json" ]]; then
  echo "KTO dataset missing, running prepare_kto_data.sh ..."
  bash "${SCRIPT_DIR}/prepare_kto_data.sh"
fi

OUTPUT_DIR="${OUTPUT_DIR:-${METHOD_OUTPUT_DIR}}"
RESUME_VALUE="${RESUME_FROM:-null}"
if [[ -n "${RESUME_FROM:-}" ]]; then
  RESUME_VALUE="${RESUME_FROM}"
fi

"${PYTHON_BIN}" - <<PY
from pathlib import Path
import yaml

src = Path("${METHOD_CONFIG}")
data = yaml.safe_load(src.read_text())
data["save_steps"] = int("${SAVE_STEPS}")
_save_total_limit = "${SAVE_TOTAL_LIMIT}"
if _save_total_limit.lower() in ("null", "none", ""):
    data["save_total_limit"] = None
else:
    data["save_total_limit"] = int(_save_total_limit)
data["learning_rate"] = float("${LEARNING_RATE}")
data["output_dir"] = "./${OUTPUT_DIR}"

_max_steps = "${MAX_STEPS}".strip()
if _max_steps:
    data["max_steps"] = int(_max_steps)
    # HF Trainer: max_steps > 0 时优先于 num_train_epochs
    data.pop("num_train_epochs", None)
else:
    data["num_train_epochs"] = float("${NUM_EPOCHS}")
    data.pop("max_steps", None)

if "${RESUME_VALUE}" != "null":
    data["resume_from_checkpoint"] = "${RESUME_VALUE}"
    data["overwrite_output_dir"] = False
else:
    data["resume_from_checkpoint"] = None
    data["overwrite_output_dir"] = True

out = Path("${RUNTIME_CONFIG}")
out.write_text(yaml.dump(data, allow_unicode=True, default_flow_style=False, sort_keys=False))
print(f"Runtime config written to {out}")
print(f"  method       : ${METHOD}")
print(f"  output_dir   : {data['output_dir']}")
print(f"  save_steps   : {data['save_steps']}")
print(f"  max_steps    : {data.get('max_steps', 'N/A')}")
print(f"  num_epochs   : {data.get('num_train_epochs', 'N/A')}")
print(f"  learning_rate: {data['learning_rate']}")
print(f"  resume_from  : {data['resume_from_checkpoint']}")
PY

bash "${SCRIPT_DIR}/monitor_gpu_memory.sh" "${GPU_LOG}" 5 &
MONITOR_PID=$!

cleanup() {
  kill "${MONITOR_PID}" 2>/dev/null || true
  wait "${MONITOR_PID}" 2>/dev/null || true
}
trap cleanup EXIT

if [[ -n "${MAX_STEPS}" ]]; then
  EST_STEPS="${MAX_STEPS}"
  STEPS_DESC="max_steps=${MAX_STEPS}"
else
  EST_STEPS="$("${PYTHON_BIN}" - <<PY
epochs = float("${NUM_EPOCHS}")
samples = int("${METHOD_DATASET_SAMPLES}")
steps_per_epoch = samples / 8  # per_device=1, grad_accum=8
print(int(epochs * steps_per_epoch))
PY
)"
  STEPS_DESC="num_epochs=${NUM_EPOCHS} (~${EST_STEPS} steps)"
fi

echo "============================================================"
echo " ${METHOD} Full Training"
echo "  config          : ${METHOD_CONFIG}"
echo "  output          : ${OUTPUT_DIR}"
echo "  save_steps      : ${SAVE_STEPS}"
echo "  train_length    : ${STEPS_DESC}"
echo "  learning_rate   : ${LEARNING_RATE}"
echo "  train log       : ${TRAIN_LOG}"
echo "  gpu log         : ${GPU_LOG}"
echo "============================================================"

"${PYTHON_BIN}" -c "import torch; print('CUDA_VISIBLE_DEVICES=', '${CUDA_VISIBLE_DEVICES}'); print('torch.cuda.is_available()=', torch.cuda.is_available()); print('device0=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

"${PYTHON_BIN}" -m llamafactory.cli train "${RUNTIME_CONFIG}" "$@" 2>&1 | tee "${TRAIN_LOG}"

echo ""
echo "Training finished (${METHOD})."
echo "  Checkpoints : ${OUTPUT_DIR}/checkpoint-*"
echo "  Train log   : ${TRAIN_LOG}"
echo "  GPU log     : ${GPU_LOG}"
echo ""
echo "Evaluate all checkpoints:"
echo "  METHOD=${METHOD} GPU_ID=${GPU_ID} bash dpo/scripts/eval_all_checkpoints_method_full.sh"
