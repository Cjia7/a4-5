#!/usr/bin/env bash
# dpo_full：训练 400 step，每 50 step 保存；MBPP 评测做到 350（不评 400）。
#
# 产出:
#   train : dpo/outputs/train_full_dpo_full/  (保留 pass@1 最优 checkpoint-best)
#   eval  : dpo/outputs/eval_full_dpo_full/checkpoint_{50,100,...,350}/
#           + best_checkpoint.json / all_checkpoints_summary.jsonl
#
# 用法:
#   GPU_ID=0 bash dpo/scripts/archive/run_dpo_full_400.sh
#
# 跳过训练、仅评测已有 checkpoint:
#   SKIP_TRAIN=1 GPU_ID=0 bash dpo/scripts/archive/run_dpo_full_400.sh
#
# 自定义输出目录（避免覆盖已有长训结果）:
#   OUTPUT_DIR=dpo/outputs/train_full_dpo_400_s50 \
#   EVAL_ROOT=dpo/outputs/eval_full_dpo_400_s50 \
#   GPU_ID=0 bash dpo/scripts/archive/run_dpo_full_400.sh
#
# 强制重跑评测:
#   FORCE_EVAL=1 GPU_ID=0 bash dpo/scripts/archive/run_dpo_full_400.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=../lib_method_full.sh
source "${SCRIPTS_DIR}/lib_method_full.sh"

DPO_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"

METHOD="dpo_full"
resolve_method "${METHOD}"

GPU_ID="${GPU_ID:-0}"
MAX_STEPS="${MAX_STEPS:-400}"
SAVE_STEPS="${SAVE_STEPS:-50}"
MAX_EVAL_STEP="${MAX_EVAL_STEP:-350}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"
# full 模型每 50 step 落盘较大，默认只保留最近 2 个；watcher 评测后只留最优
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"

OUTPUT_DIR="${OUTPUT_DIR:-${METHOD_OUTPUT_DIR}}"
EVAL_ROOT="${EVAL_ROOT:-${METHOD_EVAL_ROOT}}"

LOG_DIR="${DPO_DIR}/log/full"
mkdir -p "${LOG_DIR}"
PIPELINE_LOG="${LOG_DIR}/run_dpo_full_400.log"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

cd "${PROJECT_ROOT}"

{
  echo "============================================================"
  echo "$(date '+%Y-%m-%d %H:%M:%S') dpo_full (max_steps=${MAX_STEPS}, save_steps=${SAVE_STEPS}, max_eval=${MAX_EVAL_STEP})"
  echo "  skip_train : ${SKIP_TRAIN}"
  echo "  output_dir : ${OUTPUT_DIR}"
  echo "  eval_root  : ${EVAL_ROOT}"
  echo "  gpu        : ${CUDA_VISIBLE_DEVICES}"
  echo "  log        : ${PIPELINE_LOG}"
  echo "  eval @     : $(seq -s ', ' "${SAVE_STEPS}" "${SAVE_STEPS}" "${MAX_EVAL_STEP}")"
  echo "============================================================"
} | tee "${PIPELINE_LOG}"

METHOD="${METHOD}" GPU_ID="${GPU_ID}" \
  MAX_STEPS="${MAX_STEPS}" SAVE_STEPS="${SAVE_STEPS}" \
  MAX_EVAL_STEP="${MAX_EVAL_STEP}" \
  SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT}" \
  OUTPUT_DIR="${OUTPUT_DIR}" EVAL_ROOT="${EVAL_ROOT}" \
  SKIP_TRAIN="${SKIP_TRAIN}" FORCE_EVAL="${FORCE_EVAL}" \
  bash "${SCRIPTS_DIR}/train_and_eval_method_prune.sh" 2>&1 | tee -a "${PIPELINE_LOG}"

{
  echo ""
  echo "============================================================"
  echo " Pipeline Finished (dpo_full ${MAX_STEPS}-step, eval every ${SAVE_STEPS} up to ${MAX_EVAL_STEP})"
  echo "  train : ${OUTPUT_DIR}/checkpoint-best"
  echo "  eval  : ${EVAL_ROOT}/checkpoint_{${SAVE_STEPS}..${MAX_EVAL_STEP} step ${SAVE_STEPS}}/"
  echo "  best  : ${EVAL_ROOT}/best_checkpoint.json"
  echo "  summary: ${EVAL_ROOT}/all_checkpoints_summary.jsonl"
  echo "  pipeline log: ${PIPELINE_LOG}"
  echo "============================================================"
} | tee -a "${PIPELINE_LOG}"
