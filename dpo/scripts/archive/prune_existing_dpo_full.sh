#!/usr/bin/env bash
# 仅对已完成的 dpo_full 全部 checkpoint 做 MBPP 评测，保留 pass@1 最优，删除其余。
#
# 用法:
#   GPU_ID=0 bash dpo/scripts/archive/prune_existing_dpo_full.sh
#
# 强制重跑评测:
#   FORCE_EVAL=1 GPU_ID=0 bash dpo/scripts/archive/prune_existing_dpo_full.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export METHOD="dpo_full"
export MODE="batch"
export GPU_ID="${GPU_ID:-0}"
export FORCE="${FORCE_EVAL:-0}"
export SKIP_EXISTING="${SKIP_EXISTING:-1}"

exec bash "${SCRIPTS_DIR}/eval_and_prune_checkpoints.sh" "$@"
