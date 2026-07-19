#!/usr/bin/env bash
# 按 configs 中的 YAML 启动 PPO / GRPO 训练，按 save_steps 定期保存 checkpoint。
#
# 用法:
#   METHOD=ppo_full GPU_ID=0 bash rl/scripts/train.sh
#   METHOD=ppo_v2   GPU_ID=0 bash rl/scripts/train.sh
#   METHOD=grpo     GPU_ID=0 bash rl/scripts/train.sh   # LLaMA-Factory stage: grpo
#
# GRPO（LLaMA-Factory）推荐:
#   METHOD=grpo PYTHON_BIN=/opt/conda/envs/chenggh-sft/bin/python GPU_ID=0 bash rl/scripts/train.sh
#
# 覆盖超参（写入 runtime yaml 后生效）:
#   METHOD=grpo SAVE_STEPS=163 NUM_EPOCHS=10 MAX_STEPS=20 GPU_ID=0 bash rl/scripts/train.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib_method.sh
source "${SCRIPT_DIR}/lib_method.sh"

RL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${RL_DIR}/.." && pwd)"
LLAMA_FACTORY_DIR="${LLAMA_FACTORY_DIR:-${PROJECT_ROOT}/LlamaFactory}"

DEFAULT_PYTHON="/opt/conda/envs/chenggh-sft/bin/python"
if [[ -x "${DEFAULT_PYTHON}" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi
# Resolve to absolute path so torchrun/PATH stay aligned with PYTHON_BIN
# (avoids picking up another conda env's torchrun, e.g. active (rl) vs chenggh-sft).
PYTHON_BIN="$(command -v "${PYTHON_BIN}" 2>/dev/null || true)"
if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
  echo "PYTHON_BIN not found or not executable" >&2
  exit 1
fi
PYTHON_BIN_DIR="$(cd "$(dirname "${PYTHON_BIN}")" && pwd)"
export PATH="${PYTHON_BIN_DIR}:${PATH}"

METHOD="${METHOD:?METHOD is required (ppo_full|ppo_v2|grpo)}"
resolve_method "${METHOD}"

GPU_ID="${GPU_ID:-0}"
LOG_DIR="${RL_DIR}/log"
GPU_DIR="${RL_DIR}/gpu"
mkdir -p "${LOG_DIR}" "${GPU_DIR}"

OUTPUT_DIR="${OUTPUT_DIR:-${METHOD_OUTPUT_DIR}}"
TRAIN_LOG="${LOG_DIR}/${METHOD_RUN_NAME}.log"
GPU_LOG="${GPU_DIR}/${METHOD_RUN_NAME}.csv"
RUNTIME_CONFIG="${LOG_DIR}/.${METHOD_RUN_NAME}_runtime.yaml"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"
export PYTHONPATH="${LLAMA_FACTORY_DIR}/src:${PROJECT_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"
export DISABLE_VERSION_CHECK="${DISABLE_VERSION_CHECK:-1}"

cd "${PROJECT_ROOT}"

# ---------- 数据 & reward server ----------
if [[ ! -f "${RL_DIR}/data/code_rl_meta.json" ]]; then
  echo "[1/2] Preparing RL data..."
  "${PYTHON_BIN}" rl/scripts/prepare_rl_data.py
fi

REWARD_HOST="${REWARD_HOST:-127.0.0.1}"
REWARD_PORT="${REWARD_PORT:-8765}"
if ! curl -sf "http://${REWARD_HOST}:${REWARD_PORT}/health" >/dev/null 2>&1; then
  echo "[1/2] Starting reward server..."
  bash "${SCRIPT_DIR}/start_reward_server.sh"
else
  echo "[1/2] Reward server already running on http://${REWARD_HOST}:${REWARD_PORT}"
fi

# ---------- 从 configs 生成 runtime yaml（允许环境变量覆盖） ----------
SAVE_STEPS="${SAVE_STEPS:-}"
NUM_EPOCHS="${NUM_EPOCHS:-}"
MAX_STEPS="${MAX_STEPS:-}"
LEARNING_RATE="${LEARNING_RATE:-}"
RESUME_VALUE="${RESUME_FROM:-}"
ADDITIONAL_EPOCHS="${ADDITIONAL_EPOCHS:-}"
STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-163}"
BACKEND="${METHOD_BACKEND}"

"${PYTHON_BIN}" - <<PY
from pathlib import Path
import re
import yaml

src = Path("${METHOD_CONFIG}")
data = yaml.safe_load(src.read_text())
data["output_dir"] = "./${OUTPUT_DIR}"
reward_url = "http://${REWARD_HOST}:${REWARD_PORT}/v1/reward"
backend = "${BACKEND}"

# LF uses reward_model; legacy custom trainers used reward_url
if backend == "llamafactory" or "reward_model" in data:
    data["reward_model"] = reward_url
    data["reward_model_type"] = data.get("reward_model_type", "api")
    data.pop("reward_url", None)
else:
    data["reward_url"] = reward_url

save_steps = "${SAVE_STEPS}".strip()
if save_steps:
    data["save_steps"] = int(save_steps)

num_epochs = "${NUM_EPOCHS}".strip()
if num_epochs:
    data["num_train_epochs"] = float(num_epochs)

learning_rate = "${LEARNING_RATE}".strip()
if learning_rate:
    data["learning_rate"] = float(learning_rate)

max_steps = "${MAX_STEPS}".strip()
if max_steps:
    # transformers uses -1 for "unset"; 0 would confuse some trainers
    data["max_steps"] = int(max_steps)
    if backend == "llamafactory":
        data["num_train_epochs"] = 1.0  # ignored when max_steps > 0
    else:
        data["num_train_epochs"] = 0

resume = "${RESUME_VALUE}".strip()
if resume:
    data["resume_from_checkpoint"] = resume
    if not max_steps:
        match = re.search(r"checkpoint-(\d+)$", resume.rstrip("/"))
        start_step = int(match.group(1)) if match else 0
        extra_epochs = float("${ADDITIONAL_EPOCHS}".strip() or "3")
        steps_per_epoch = int("${STEPS_PER_EPOCH}")
        data["max_steps"] = start_step + int(extra_epochs * steps_per_epoch)
        if backend != "llamafactory":
            data["num_train_epochs"] = 0
            data["start_step"] = start_step
else:
    data.pop("resume_from_checkpoint", None)

out = Path("${RUNTIME_CONFIG}")
out.write_text(yaml.dump(data, allow_unicode=True, default_flow_style=False, sort_keys=False))
print(f"Runtime config written to {out}")
print(f"  method     : ${METHOD}")
print(f"  backend    : {backend}")
print(f"  config     : ${METHOD_CONFIG}")
print(f"  stage      : {data.get('stage')}")
print(f"  output_dir : {data['output_dir']}")
print(f"  save_steps : {data.get('save_steps')}")
print(f"  epochs     : {data.get('num_train_epochs')}")
print(f"  max_steps  : {data.get('max_steps')}")
print(f"  lr         : {data.get('learning_rate')}")
print(f"  resume     : {data.get('resume_from_checkpoint')}")
PY

MONITOR_SCRIPT="${PROJECT_ROOT}/dpo/scripts/monitor_gpu_memory.sh"
if [[ -f "${MONITOR_SCRIPT}" ]]; then
  bash "${MONITOR_SCRIPT}" "${GPU_LOG}" 5 &
  MONITOR_PID=$!
  cleanup() {
    kill "${MONITOR_PID}" 2>/dev/null || true
    wait "${MONITOR_PID}" 2>/dev/null || true
  }
  trap cleanup EXIT
fi

echo "============================================================"
echo " ${METHOD} Training"
echo "  backend  : ${METHOD_BACKEND}"
echo "  config   : ${METHOD_CONFIG}"
echo "  runtime  : ${RUNTIME_CONFIG}"
echo "  output   : ${OUTPUT_DIR}"
echo "  log      : ${TRAIN_LOG}"
echo "============================================================"

"${PYTHON_BIN}" -c "import torch; print('CUDA_VISIBLE_DEVICES=', '${CUDA_VISIBLE_DEVICES}'); print('torch.cuda.is_available()=', torch.cuda.is_available()); print('device0=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

if [[ "${METHOD_BACKEND}" == "llamafactory" ]]; then
  export FORCE_TORCHRUN="${FORCE_TORCHRUN:-1}"
  "${PYTHON_BIN}" -m llamafactory.cli train "${RUNTIME_CONFIG}" "$@" 2>&1 | tee "${TRAIN_LOG}"
elif [[ "${METHOD_BACKEND}" == "custom_ppo" ]]; then
  TRAINER_SCRIPT="${PROJECT_ROOT}/rl/scripts/train_ppo.py"
  if [[ ! -f "${TRAINER_SCRIPT}" ]]; then
    echo "Missing custom PPO trainer: ${TRAINER_SCRIPT}" >&2
    exit 1
  fi
  "${PYTHON_BIN}" "${TRAINER_SCRIPT}" --config "${RUNTIME_CONFIG}" "$@" 2>&1 | tee "${TRAIN_LOG}"
else
  echo "Unknown METHOD_BACKEND=${METHOD_BACKEND}" >&2
  exit 1
fi

echo ""
echo "Training finished (${METHOD})."
echo "  Checkpoints : ${OUTPUT_DIR}/checkpoint-*"
echo "  Train log   : ${TRAIN_LOG}"
echo "  GPU log     : ${GPU_LOG}"
echo ""
echo "Evaluate all checkpoints:"
echo "  METHOD=${METHOD} GPU_ID=${GPU_ID} bash rl/scripts/eval_all_checkpoints.sh"
echo "Or train + eval:"
echo "  METHOD=${METHOD} GPU_ID=${GPU_ID} bash rl/scripts/train_and_eval.sh"
