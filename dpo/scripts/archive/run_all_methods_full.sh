#!/usr/bin/env bash
# 依次运行 dpo_full、dpo_lora、kto、orpo 四种方法的训练 + 全 checkpoint 评测。
# 日志: dpo/log/full/   GPU: dpo/gpu/full/
#
# 用法（默认按顺序跑全部四种方法）:
#   GPU_ID=0 bash dpo/scripts/archive/run_all_methods_full.sh
#
# 只跑部分方法（逗号分隔）:
#   METHODS=dpo_lora,kto GPU_ID=0 bash dpo/scripts/archive/run_all_methods_full.sh
#
# 全部跳过训练，只评测:
#   SKIP_TRAIN=1 GPU_ID=0 bash dpo/scripts/archive/run_all_methods_full.sh
#
# 自定义 checkpoint 间隔:
#   SAVE_STEPS=400 GPU_ID=0 bash dpo/scripts/archive/run_all_methods_full.sh
#
# 某个方法失败后继续下一个:
#   CONTINUE_ON_ERROR=1 GPU_ID=0 bash dpo/scripts/archive/run_all_methods_full.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=../lib_method_full.sh
source "${SCRIPTS_DIR}/lib_method_full.sh"

DPO_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"

GPU_ID="${GPU_ID:-0}"
SAVE_STEPS="${SAVE_STEPS:-400}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"

LOG_DIR="${DPO_DIR}/log/full"
mkdir -p "${LOG_DIR}"
PIPELINE_LOG="${LOG_DIR}/run_all_methods_full.log"

if [[ -n "${METHODS:-}" ]]; then
  IFS=',' read -ra SELECTED <<< "${METHODS}"
else
  SELECTED=("${ALL_METHODS[@]}")
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

cd "${PROJECT_ROOT}"

{
  echo "============================================================"
  echo "$(date '+%Y-%m-%d %H:%M:%S') Run All Methods Full Pipeline"
  echo "  methods       : ${SELECTED[*]}"
  echo "  save_steps    : ${SAVE_STEPS}"
  echo "  skip_train    : ${SKIP_TRAIN}"
  echo "  gpu_id        : ${GPU_ID}"
  echo "  pipeline log  : ${PIPELINE_LOG}"
  echo "============================================================"
} | tee "${PIPELINE_LOG}"

failures=()

for method in "${SELECTED[@]}"; do
  method="$(echo "${method}" | xargs)"
  [[ -z "${method}" ]] && continue

  {
    echo ""
    echo "############################################################"
    echo "# Starting: ${method}"
    echo "############################################################"
  } | tee -a "${PIPELINE_LOG}"

  if METHOD="${method}" GPU_ID="${GPU_ID}" SAVE_STEPS="${SAVE_STEPS}" SKIP_TRAIN="${SKIP_TRAIN}" \
    bash "${SCRIPTS_DIR}/train_and_eval_method_full.sh" 2>&1 | tee -a "${PIPELINE_LOG}"; then
    echo "[ok] ${method}" | tee -a "${PIPELINE_LOG}"
  else
    echo "[fail] ${method}" | tee -a "${PIPELINE_LOG}" >&2
    failures+=("${method}")
    if [[ "${CONTINUE_ON_ERROR}" != "1" ]]; then
      echo "Stopped on failure. Set CONTINUE_ON_ERROR=1 to skip and continue." | tee -a "${PIPELINE_LOG}" >&2
      exit 1
    fi
  fi
done

{
  echo ""
  echo "============================================================"
  echo " All Methods Pipeline Finished"
  if [[ ${#failures[@]} -gt 0 ]]; then
    echo "  failures: ${failures[*]}"
  else
    echo "  status  : all succeeded"
  fi
  echo ""
  echo " Per-method outputs:"
  for method in "${SELECTED[@]}"; do
    method="$(echo "${method}" | xargs)"
    [[ -z "${method}" ]] && continue
    resolve_method "${method}" || continue
    echo "  ${method}:"
    echo "    train : ${METHOD_OUTPUT_DIR}"
    echo "    eval  : ${METHOD_EVAL_ROOT}/all_checkpoints_summary.jsonl"
    echo "    log   : dpo/log/full/${METHOD_RUN_NAME}.log"
    echo "    gpu   : dpo/gpu/full/${METHOD_RUN_NAME}.csv"
  done
  echo "============================================================"
} | tee -a "${PIPELINE_LOG}"

if [[ ${#failures[@]} -gt 0 ]]; then
  exit 1
fi
