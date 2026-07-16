#!/usr/bin/env bash
# KTO + ORPO：各训练 800 step，在 400 / 800 step 自动 MBPP 评测（eval+prune watcher）。
#
# 产出:
#   KTO  : dpo/outputs/train_lora_kto_full/  + dpo/outputs/eval_lora_kto_full/
#   ORPO : dpo/outputs/train_lora_orpo_full/ + dpo/outputs/eval_lora_orpo_full/
#
# 用法:
#   GPU_ID=0 bash dpo/scripts/archive/run_kto_orpo_800.sh
#
# 只跑其中一个:
#   METHODS=kto GPU_ID=0 bash dpo/scripts/archive/run_kto_orpo_800.sh
#   METHODS=orpo GPU_ID=0 bash dpo/scripts/archive/run_kto_orpo_800.sh
#
# 跳过训练、仅评测已有 checkpoint:
#   SKIP_TRAIN=1 METHODS=kto,orpo GPU_ID=0 bash dpo/scripts/archive/run_kto_orpo_800.sh
#
# 某个方法失败后继续跑下一个:
#   CONTINUE_ON_ERROR=1 GPU_ID=0 bash dpo/scripts/archive/run_kto_orpo_800.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=../lib_method_full.sh
source "${SCRIPTS_DIR}/lib_method_full.sh"

DPO_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"

GPU_ID="${GPU_ID:-0}"
MAX_STEPS="${MAX_STEPS:-800}"
SAVE_STEPS="${SAVE_STEPS:-400}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"

TRAIN_METHODS=(kto orpo)
if [[ -n "${METHODS:-}" ]]; then
  IFS=',' read -ra TRAIN_METHODS <<< "${METHODS}"
fi

LOG_DIR="${DPO_DIR}/log/full"
mkdir -p "${LOG_DIR}"
PIPELINE_LOG="${LOG_DIR}/run_kto_orpo_800.log"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

cd "${PROJECT_ROOT}"

{
  echo "============================================================"
  echo "$(date '+%Y-%m-%d %H:%M:%S') KTO + ORPO (max_steps=${MAX_STEPS}, save_steps=${SAVE_STEPS})"
  echo "  methods   : ${TRAIN_METHODS[*]}"
  echo "  skip_train: ${SKIP_TRAIN}"
  echo "  gpu       : ${CUDA_VISIBLE_DEVICES}"
  echo "  log       : ${PIPELINE_LOG}"
  echo "============================================================"
} | tee "${PIPELINE_LOG}"

failures=()

for method in "${TRAIN_METHODS[@]}"; do
  method="$(echo "${method}" | xargs)"
  [[ -z "${method}" ]] && continue

  if [[ "${method}" != "kto" && "${method}" != "orpo" ]]; then
    echo "[skip] unsupported method in this script: ${method} (only kto|orpo)" | tee -a "${PIPELINE_LOG}"
    continue
  fi

  {
    echo ""
    echo "############################################################"
    echo "# ${method}: train ${MAX_STEPS} steps, eval @ ${SAVE_STEPS} & ${MAX_STEPS}"
    echo "############################################################"
  } | tee -a "${PIPELINE_LOG}"

  if METHOD="${method}" GPU_ID="${GPU_ID}" \
    MAX_STEPS="${MAX_STEPS}" SAVE_STEPS="${SAVE_STEPS}" \
    SKIP_TRAIN="${SKIP_TRAIN}" FORCE_EVAL="${FORCE_EVAL}" \
    bash "${SCRIPTS_DIR}/train_and_eval_method_prune.sh" 2>&1 | tee -a "${PIPELINE_LOG}"; then
    echo "[ok] ${method}" | tee -a "${PIPELINE_LOG}"
  else
    echo "[fail] ${method}" | tee -a "${PIPELINE_LOG}" >&2
    failures+=("${method}")
    if [[ "${CONTINUE_ON_ERROR}" != "1" ]]; then
      echo "Stopped on failure. Set CONTINUE_ON_ERROR=1 to continue." | tee -a "${PIPELINE_LOG}" >&2
      exit 1
    fi
  fi
done

{
  echo ""
  echo "============================================================"
  echo " Pipeline Finished (KTO/ORPO ${MAX_STEPS}-step)"
  if [[ ${#failures[@]} -gt 0 ]]; then
    echo "  failures: ${failures[*]}"
  else
    echo "  status  : all succeeded"
  fi
  echo ""
  for method in "${TRAIN_METHODS[@]}"; do
    method="$(echo "${method}" | xargs)"
    [[ -z "${method}" || ("${method}" != "kto" && "${method}" != "orpo") ]] && continue
    resolve_method "${method}" || continue
    echo "  ${method}:"
    echo "    train : ${METHOD_OUTPUT_DIR}/checkpoint-best"
    echo "    eval  : ${METHOD_EVAL_ROOT}/checkpoint_${SAVE_STEPS}/  &  checkpoint_${MAX_STEPS}/"
    echo "    best  : ${METHOD_EVAL_ROOT}/best_checkpoint.json"
    echo "    summary: ${METHOD_EVAL_ROOT}/all_checkpoints_summary.jsonl"
  done
  echo "  pipeline log: ${PIPELINE_LOG}"
  echo "============================================================"
} | tee -a "${PIPELINE_LOG}"

if [[ ${#failures[@]} -gt 0 ]]; then
  exit 1
fi
