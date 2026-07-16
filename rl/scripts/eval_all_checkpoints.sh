#!/usr/bin/env bash
# 对指定方法训练目录下的所有 checkpoint 依次做 MBPP 评测。
#
# 用法:
#   METHOD=ppo_full GPU_ID=0 bash rl/scripts/eval_all_checkpoints.sh
#   METHOD=ppo_v2   GPU_ID=0 bash rl/scripts/eval_all_checkpoints.sh
#   METHOD=grpo     GPU_ID=0 bash rl/scripts/eval_all_checkpoints.sh
#
# 也可直接指定路径:
#   TRAIN_OUTPUT_DIR=rl/outputs/train_lora_ppo_v2 \
#   EVAL_ROOT=rl/outputs/eval_lora_ppo_v2 \
#   GPU_ID=0 bash rl/scripts/eval_all_checkpoints.sh
#
# 只评测尚未出结果的 checkpoint（默认）:
#   SKIP_EXISTING=1 METHOD=grpo GPU_ID=0 bash rl/scripts/eval_all_checkpoints.sh
#
# 强制重跑全部:
#   FORCE=1 METHOD=ppo_v2 GPU_ID=0 bash rl/scripts/eval_all_checkpoints.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib_method.sh
source "${SCRIPT_DIR}/lib_method.sh"

PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

DEFAULT_PYTHON="/opt/conda/envs/cjqsft/bin/python"
if [[ -x "${DEFAULT_PYTHON}" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

GPU_ID="${GPU_ID:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
FORCE="${FORCE:-0}"
INCLUDE_ROOT="${INCLUDE_ROOT:-0}"

if [[ -n "${METHOD:-}" ]]; then
  resolve_method "${METHOD}"
  TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${METHOD_OUTPUT_DIR}}"
  EVAL_ROOT="${EVAL_ROOT:-${METHOD_EVAL_ROOT}}"
else
  TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-rl/outputs/train_lora_ppo_full}"
  EVAL_ROOT="${EVAL_ROOT:-rl/outputs/eval_lora_ppo_full}"
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

cd "${PROJECT_ROOT}"

if [[ ! -d "${TRAIN_OUTPUT_DIR}" ]]; then
  echo "Training output dir not found: ${TRAIN_OUTPUT_DIR}" >&2
  exit 1
fi

mapfile -t CHECKPOINT_DIRS < <(
  ls -d "${TRAIN_OUTPUT_DIR}"/checkpoint-* 2>/dev/null | sort -V || true
)

if [[ "${INCLUDE_ROOT}" == "1" && -f "${TRAIN_OUTPUT_DIR}/adapter_config.json" ]]; then
  CHECKPOINT_DIRS+=("${TRAIN_OUTPUT_DIR}")
fi

if [[ ${#CHECKPOINT_DIRS[@]} -eq 0 ]]; then
  echo "No checkpoints found under ${TRAIN_OUTPUT_DIR}" >&2
  exit 1
fi

LATEST_STEP="$(
  ls -1 "${TRAIN_OUTPUT_DIR}" 2>/dev/null \
    | sed -n 's/^checkpoint-\([0-9][0-9]*\)$/\1/p' \
    | sort -n \
    | tail -1 || true
)"

eval_name_for() {
  local ckpt_path="$1"
  local base
  base="$(basename "${ckpt_path}")"
  if [[ "${base}" == checkpoint-* ]]; then
    echo "checkpoint_${base#checkpoint-}"
  elif [[ -n "${LATEST_STEP}" ]]; then
    echo "final"
  else
    echo "root"
  fi
}

echo "============================================================"
echo " MBPP Eval — All Checkpoints"
echo "  method     : ${METHOD:-"(custom paths)"}"
echo "  train dir  : ${TRAIN_OUTPUT_DIR}"
echo "  eval root  : ${EVAL_ROOT}"
echo "  checkpoints: ${#CHECKPOINT_DIRS[@]}"
echo "  skip done  : ${SKIP_EXISTING}  force: ${FORCE}"
echo "============================================================"

mkdir -p "${EVAL_ROOT}"
SUMMARY_FILE="${EVAL_ROOT}/all_checkpoints_summary.jsonl"
: > "${SUMMARY_FILE}.tmp"

run_count=0
skip_count=0
fail_count=0

for ckpt in "${CHECKPOINT_DIRS[@]}"; do
  name="$(eval_name_for "${ckpt}")"
  out_dir="${EVAL_ROOT}/${name}"
  metrics="${out_dir}/mbpp_metrics.json"

  if [[ "${FORCE}" != "1" && "${SKIP_EXISTING}" == "1" && -f "${metrics}" ]]; then
    echo "[skip] ${name} — already evaluated (${metrics})"
    skip_count=$((skip_count + 1))
    "${PYTHON_BIN}" - <<PY >> "${SUMMARY_FILE}.tmp"
import json
from pathlib import Path
m = json.loads(Path("${metrics}").read_text())
print(json.dumps({
    "name": "${name}",
    "model_path": m.get("model_path", "${ckpt}"),
    "pass_at_1": m.get("pass_at_1"),
    "syntax_pass_rate": m.get("syntax_pass_rate"),
    "avg_test_pass_rate": m.get("avg_test_pass_rate"),
    "passed_tasks": m.get("passed_tasks"),
    "num_tasks": m.get("num_tasks"),
    "status": "skipped_existing",
}, ensure_ascii=False))
PY
    continue
  fi

  echo ""
  echo ">>> Evaluating ${name}"
  echo "    model : ${ckpt}"
  echo "    output: ${out_dir}"

  if RL_MODEL_PATH="${ckpt}" OUTPUT_DIR="${out_dir}" GPU_ID="${GPU_ID}" \
    bash "${SCRIPT_DIR}/eval.sh"; then
    run_count=$((run_count + 1))
    "${PYTHON_BIN}" - <<PY >> "${SUMMARY_FILE}.tmp"
import json
from pathlib import Path
m = json.loads(Path("${metrics}").read_text())
print(json.dumps({
    "name": "${name}",
    "model_path": m.get("model_path", "${ckpt}"),
    "pass_at_1": m.get("pass_at_1"),
    "syntax_pass_rate": m.get("syntax_pass_rate"),
    "avg_test_pass_rate": m.get("avg_test_pass_rate"),
    "passed_tasks": m.get("passed_tasks"),
    "num_tasks": m.get("num_tasks"),
    "status": "ok",
}, ensure_ascii=False))
PY
  else
    fail_count=$((fail_count + 1))
    echo "[fail] ${name}" >&2
    echo "{\"name\":\"${name}\",\"model_path\":\"${ckpt}\",\"status\":\"failed\"}" >> "${SUMMARY_FILE}.tmp"
  fi
done

mv "${SUMMARY_FILE}.tmp" "${SUMMARY_FILE}"

echo ""
echo "============================================================"
echo " Summary (${run_count} run, ${skip_count} skipped, ${fail_count} failed)"
echo "============================================================"
"${PYTHON_BIN}" - <<PY
import json
from pathlib import Path

rows = []
for line in Path("${SUMMARY_FILE}").read_text().splitlines():
    if line.strip():
        rows.append(json.loads(line))

rows.sort(key=lambda r: (
    0 if r.get("name") == "final" else 1,
    int(r["name"].split("_", 1)[1]) if r.get("name", "").startswith("checkpoint_") else 10**9,
))

print(f"{'checkpoint':<18} {'pass@1':>8} {'syntax':>8} {'avg_test':>9} {'passed':>8}  status")
print("-" * 70)
for r in rows:
    name = r.get("name", "?")
    if r.get("status") == "failed":
        print(f"{name:<18} {'—':>8} {'—':>8} {'—':>9} {'—':>8}  failed")
        continue
    p1 = r.get("pass_at_1")
    syn = r.get("syntax_pass_rate")
    avg = r.get("avg_test_pass_rate")
    passed = r.get("passed_tasks")
    num = r.get("num_tasks")
    passed_str = f"{passed}/{num}" if passed is not None and num is not None else "—"
    p1_str = f"{p1:>7.2%}" if p1 is not None else f"{'—':>8}"
    syn_str = f"{syn:>7.2%}" if syn is not None else f"{'—':>8}"
    avg_str = f"{avg:>8.2%}" if avg is not None else f"{'—':>9}"
    print(f"{name:<18} {p1_str} {syn_str} {avg_str} {passed_str:>8}  {r.get('status', '')}")

if rows:
    ok_rows = [r for r in rows if r.get("pass_at_1") is not None]
    if ok_rows:
        best = max(ok_rows, key=lambda r: r["pass_at_1"])
        print("-" * 70)
        print(f"Best pass@1: {best['name']} = {best['pass_at_1']:.2%}")

print(f"\nFull summary: ${SUMMARY_FILE}")
PY

echo ""
echo "Compare with baselines:"
echo "  PPO full : rl/outputs/eval_lora_ppo_full/all_checkpoints_summary.jsonl"
echo "  PPO v2   : rl/outputs/eval_lora_ppo_v2/all_checkpoints_summary.jsonl"
echo "  GRPO     : rl/outputs/eval_lora_grpo_full/all_checkpoints_summary.jsonl"
echo "  KTO      : dpo/outputs/eval_lora_kto/mbpp_metrics.json"
