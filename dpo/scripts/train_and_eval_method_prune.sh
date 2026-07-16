#!/usr/bin/env bash
# 训练 + 逐 checkpoint 评测裁剪：训练期间后台监控新 checkpoint，评测后只保留最优。
# 日志: dpo/log/full/   GPU: dpo/gpu/full/
#
# 用法:
#   METHOD=dpo_lora GPU_ID=0 bash dpo/scripts/train_and_eval_method_prune.sh
#
# 跳过训练，仅对已有 checkpoint 做 eval+prune:
#   METHOD=dpo_lora SKIP_TRAIN=1 GPU_ID=0 bash dpo/scripts/train_and_eval_method_prune.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib_method_full.sh
source "${SCRIPT_DIR}/lib_method_full.sh"

DPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"

METHOD="${METHOD:?METHOD is required (dpo_full|dpo_lora|kto|orpo)}"
resolve_method "${METHOD}"

GPU_ID="${GPU_ID:-0}"
SAVE_STEPS="${SAVE_STEPS:-400}"
MAX_STEPS="${MAX_STEPS:-}"
MAX_EVAL_STEP="${MAX_EVAL_STEP:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${METHOD_OUTPUT_DIR}}"
EVAL_ROOT="${EVAL_ROOT:-${METHOD_EVAL_ROOT}}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

cd "${PROJECT_ROOT}"

DONE_MARKER="${OUTPUT_DIR}/.training_done"
rm -f "${DONE_MARKER}"

if [[ "${SKIP_TRAIN}" != "1" ]]; then
  echo "========== Phase 1: ${METHOD} Training (with eval+prune watcher) =========="

  MODE=watch RUN_NAME="${METHOD_RUN_NAME}" TRAIN_OUTPUT_DIR="${OUTPUT_DIR}" EVAL_ROOT="${EVAL_ROOT}" \
    GPU_ID="${GPU_ID}" FORCE="${FORCE_EVAL}" MAX_EVAL_STEP="${MAX_EVAL_STEP}" \
    bash "${SCRIPT_DIR}/eval_and_prune_checkpoints.sh" &
  WATCHER_PID=$!

  train_ok=0
  if METHOD="${METHOD}" GPU_ID="${GPU_ID}" OUTPUT_DIR="${OUTPUT_DIR}" SAVE_STEPS="${SAVE_STEPS}" \
    MAX_STEPS="${MAX_STEPS}" \
    SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}" \
    bash "${SCRIPT_DIR}/train_method_full.sh"; then
    train_ok=1
  fi

  touch "${DONE_MARKER}"

  if kill -0 "${WATCHER_PID}" 2>/dev/null; then
    wait "${WATCHER_PID}" || true
  fi

  if [[ "${train_ok}" -ne 1 ]]; then
    echo "[fail] training ${METHOD}" >&2
    exit 1
  fi
else
  echo "========== Phase 1: Skip training — eval+prune existing checkpoints =========="
  METHOD="${METHOD}" RUN_NAME="${METHOD_RUN_NAME}" TRAIN_OUTPUT_DIR="${OUTPUT_DIR}" EVAL_ROOT="${EVAL_ROOT}" \
    GPU_ID="${GPU_ID}" FORCE="${FORCE_EVAL}" MAX_EVAL_STEP="${MAX_EVAL_STEP}" MODE=batch \
    bash "${SCRIPT_DIR}/eval_and_prune_checkpoints.sh"
fi

echo ""
echo "========== Pipeline Complete (${METHOD}, prune mode) =========="
echo "  Train output (best only): ${OUTPUT_DIR}/checkpoint-best -> ..."
echo "  Eval summary            : ${EVAL_ROOT}/all_checkpoints_summary.jsonl"
echo "  Best manifest           : ${EVAL_ROOT}/best_checkpoint.json"
echo "  Best eval                 : ${EVAL_ROOT}/best/"
echo "  Train log                 : dpo/log/full/${METHOD_RUN_NAME}.log"
echo "  Train GPU                 : dpo/gpu/full/${METHOD_RUN_NAME}.csv"
echo "  Eval+prune log            : dpo/log/full/eval_prune_${METHOD_RUN_NAME}.log"
echo "  Eval+prune GPU            : dpo/gpu/full/eval_prune_${METHOD_RUN_NAME}.csv"
