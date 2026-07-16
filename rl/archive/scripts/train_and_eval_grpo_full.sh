#!/usr/bin/env bash
# 一键：正式 GRPO 训练 + MBPP 评估（最终 checkpoint + 中间 checkpoint）
#
# 用法:
#   GPU_ID=0 bash rl/scripts/train_and_eval_grpo_full.sh
#
# 若已有训练结果，只评估:
#   SKIP_TRAIN=1 RL_MODEL_PATH=rl/outputs/train_lora_grpo_full GPU_ID=0 bash rl/scripts/train_and_eval_grpo_full.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${RL_DIR}/.." && pwd)"

DEFAULT_PYTHON="/opt/conda/envs/cjqsft/bin/python"
if [[ -x "${DEFAULT_PYTHON}" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

GPU_ID="${GPU_ID:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-rl/outputs/train_lora_grpo_full}"
EVAL_ROOT="${EVAL_ROOT:-rl/outputs/eval_lora_grpo_full}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

cd "${PROJECT_ROOT}"

if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  echo "========== Phase 1: GRPO Training =========="
  GPU_ID="${GPU_ID}" OUTPUT_DIR="${OUTPUT_DIR}" bash "${SCRIPT_DIR}/train_rl_grpo_full.sh"
fi

echo ""
echo "========== Phase 2: MBPP Evaluation =========="

LATEST_STEP="$(ls -1 "${OUTPUT_DIR}" 2>/dev/null | sed -n 's/^checkpoint-\([0-9][0-9]*\)$/\1/p' | sort -n | tail -1 || true)"
if [[ -n "${LATEST_STEP}" && -d "${OUTPUT_DIR}/checkpoint-${LATEST_STEP}" ]]; then
  FINAL_CKPT="${OUTPUT_DIR}/checkpoint-${LATEST_STEP}"
else
  FINAL_CKPT="${OUTPUT_DIR}"
fi

echo "Evaluating final checkpoint: ${FINAL_CKPT}"
RL_MODEL_PATH="${FINAL_CKPT}" OUTPUT_DIR="${EVAL_ROOT}/final" GPU_ID="${GPU_ID}" \
  bash "${SCRIPT_DIR}/eval.sh"

for frac in 0.5 0.75; do
  steps=$("${PYTHON_BIN}" - <<PY
import json, pathlib
cfg = pathlib.Path("${OUTPUT_DIR}/train_config.json")
if not cfg.exists():
    raise SystemExit(0)
data = json.loads(cfg.read_text())
max_steps = int(data.get("max_steps", 0))
print(max(1, int(max_steps * ${frac})))
PY
)
  mid_ckpt="${OUTPUT_DIR}/checkpoint-${steps}"
  if [[ -d "${mid_ckpt}" ]]; then
    echo "Evaluating mid checkpoint (${frac}): ${mid_ckpt}"
    RL_MODEL_PATH="${mid_ckpt}" OUTPUT_DIR="${EVAL_ROOT}/checkpoint_${steps}" GPU_ID="${GPU_ID}" \
      bash "${SCRIPT_DIR}/eval.sh" || true
  fi
done

echo ""
echo "========== Results Summary =========="
for metrics in "${EVAL_ROOT}"/final/mbpp_metrics.json "${EVAL_ROOT}"/checkpoint_*/mbpp_metrics.json; do
  if [[ -f "${metrics}" ]]; then
    echo "--- ${metrics} ---"
    "${PYTHON_BIN}" -c "import json; m=json.load(open('${metrics}')); print(f\"pass@1={m.get('pass_at_1',0):.4f}  syntax={m.get('syntax_pass_rate',0):.4f}\")"
  fi
done

echo ""
echo "Compare with baselines:"
echo "  PPO:  rl/outputs/eval_lora_ppo_full/checkpoint_163/mbpp_metrics.json"
echo "  KTO:  dpo/outputs/eval_lora_kto/mbpp_metrics.json"
