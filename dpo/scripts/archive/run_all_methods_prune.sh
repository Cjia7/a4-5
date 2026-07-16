#!/usr/bin/env bash
# 磁盘友好版全流程：
#   1. 先对已跑完的 dpo_full 全部 checkpoint 评测，只保留最优，删除其余
#   2. 再依次训练 dpo_lora / kto / orpo；每个 checkpoint 评测后立即裁剪，只留最优
#
# 日志: dpo/log/full/    GPU: dpo/gpu/full/
#
# 用法:
#   GPU_ID=0 bash dpo/scripts/archive/run_all_methods_prune.sh
#
# 跳过 Phase 0（dpo_full 已 prune 过）:
#   SKIP_DPO_FULL_PRUNE=1 GPU_ID=0 bash dpo/scripts/archive/run_all_methods_prune.sh
#
# 只跑部分方法（不含 dpo_full 重训，Phase 0 仍会执行除非 SKIP_DPO_FULL_PRUNE=1）:
#   METHODS=dpo_lora,kto,orpo GPU_ID=0 bash dpo/scripts/archive/run_all_methods_prune.sh
#
# 某个方法失败后继续:
#   CONTINUE_ON_ERROR=1 GPU_ID=0 bash dpo/scripts/archive/run_all_methods_prune.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=../lib_method_full.sh
source "${SCRIPTS_DIR}/lib_method_full.sh"

DPO_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"

GPU_ID="${GPU_ID:-0}"
SAVE_STEPS="${SAVE_STEPS:-400}"
SKIP_DPO_FULL_PRUNE="${SKIP_DPO_FULL_PRUNE:-0}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"

LOG_DIR="${DPO_DIR}/log/full"
mkdir -p "${LOG_DIR}"
PIPELINE_LOG="${LOG_DIR}/run_all_methods_prune.log"

# 训练顺序：dpo_full 已完成后不再重训；其余三种依次训练+prune
TRAIN_METHODS=(dpo_lora kto orpo)
if [[ -n "${METHODS:-}" ]]; then
  IFS=',' read -ra TRAIN_METHODS <<< "${METHODS}"
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

cd "${PROJECT_ROOT}"

{
  echo "============================================================"
  echo "$(date '+%Y-%m-%d %H:%M:%S') Run All Methods — Eval+Prune (disk-efficient)"
  echo "  train methods : ${TRAIN_METHODS[*]}"
  echo "  save_steps    : ${SAVE_STEPS}"
  echo "  skip dpo_full prune: ${SKIP_DPO_FULL_PRUNE}"
  echo "  pipeline log  : ${PIPELINE_LOG}"
  echo "============================================================"
} | tee "${PIPELINE_LOG}"

failures=()

# ── Phase 0: 已完成的 dpo_full — 评测全部 checkpoint，只保留最优 ─────────────
if [[ "${SKIP_DPO_FULL_PRUNE}" != "1" ]]; then
  resolve_method "dpo_full"
  DPO_FULL_TRAIN="${METHOD_OUTPUT_DIR}"
  DPO_FULL_EVAL="${METHOD_EVAL_ROOT}"
  DPO_FULL_RUN="${METHOD_RUN_NAME}"

  ckpt_count="$(ls -d "${DPO_FULL_TRAIN}"/checkpoint-* 2>/dev/null | wc -l | tr -d ' ')"
  {
    echo ""
    echo "############################################################"
    echo "# Phase 0: Prune existing dpo_full (${ckpt_count} checkpoints)"
    echo "############################################################"
  } | tee -a "${PIPELINE_LOG}"

  if [[ "${ckpt_count}" -gt 1 ]]; then
    if METHOD=dpo_full RUN_NAME="${DPO_FULL_RUN}" TRAIN_OUTPUT_DIR="${DPO_FULL_TRAIN}" \
      EVAL_ROOT="${DPO_FULL_EVAL}" GPU_ID="${GPU_ID}" FORCE="${FORCE_EVAL}" MODE=batch \
      bash "${SCRIPTS_DIR}/eval_and_prune_checkpoints.sh" 2>&1 | tee -a "${PIPELINE_LOG}"; then
      echo "[ok] dpo_full prune" | tee -a "${PIPELINE_LOG}"
    else
      echo "[fail] dpo_full prune" | tee -a "${PIPELINE_LOG}" >&2
      failures+=("dpo_full_prune")
      if [[ "${CONTINUE_ON_ERROR}" != "1" ]]; then
        exit 1
      fi
    fi
  elif [[ "${ckpt_count}" -eq 1 ]]; then
    echo "[skip] dpo_full already has only 1 checkpoint" | tee -a "${PIPELINE_LOG}"
  else
    echo "[warn] no dpo_full checkpoints found at ${DPO_FULL_TRAIN}" | tee -a "${PIPELINE_LOG}"
  fi
else
  echo "[skip] Phase 0 dpo_full prune (SKIP_DPO_FULL_PRUNE=1)" | tee -a "${PIPELINE_LOG}"
fi

# ── Phase 1+: 依次训练其余方法（逐 checkpoint 评测+裁剪）────────────────────
for method in "${TRAIN_METHODS[@]}"; do
  method="$(echo "${method}" | xargs)"
  [[ -z "${method}" ]] && continue
  if [[ "${method}" == "dpo_full" ]]; then
    echo "[skip] dpo_full training — already completed, pruned in Phase 0" | tee -a "${PIPELINE_LOG}"
    continue
  fi

  {
    echo ""
    echo "############################################################"
    echo "# Training+Prune: ${method}"
    echo "############################################################"
  } | tee -a "${PIPELINE_LOG}"

  if METHOD="${method}" GPU_ID="${GPU_ID}" SAVE_STEPS="${SAVE_STEPS}" FORCE_EVAL="${FORCE_EVAL}" \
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
  echo " Pipeline Finished (eval+prune mode)"
  if [[ ${#failures[@]} -gt 0 ]]; then
    echo "  failures: ${failures[*]}"
  else
    echo "  status  : all succeeded"
  fi
  echo ""
  echo " Best checkpoints:"
  resolve_method "dpo_full"
  echo "  dpo_full : ${METHOD_OUTPUT_DIR}/checkpoint-best"
  echo "           ${METHOD_EVAL_ROOT}/best_checkpoint.json"
  for method in "${TRAIN_METHODS[@]}"; do
    method="$(echo "${method}" | xargs)"
    [[ -z "${method}" || "${method}" == "dpo_full" ]] && continue
    resolve_method "${method}" || continue
    echo "  ${method}: ${METHOD_OUTPUT_DIR}/checkpoint-best"
    echo "           ${METHOD_EVAL_ROOT}/best_checkpoint.json"
  done
  echo "  pipeline log: ${PIPELINE_LOG}"
  echo "============================================================"
} | tee -a "${PIPELINE_LOG}"

if [[ ${#failures[@]} -gt 0 ]]; then
  exit 1
fi
