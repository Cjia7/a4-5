#!/usr/bin/env bash
# 对 SimPO 训练目录 (train_lora_simpo_full) 下所有 checkpoint 依次做 MBPP 评测。
# 最新 step 的结果写入 eval_lora_simpo_full/final/，其余为 checkpoint_<step>/。
#
# 用法:
#   GPU_ID=0 bash dpo/scripts/archive/eval_all_checkpoints_simpo_full.sh
#
# 只评测尚未出结果的 checkpoint（默认）:
#   SKIP_EXISTING=1 GPU_ID=0 bash dpo/scripts/archive/eval_all_checkpoints_simpo_full.sh
#
# 强制重跑全部:
#   FORCE=1 GPU_ID=0 bash dpo/scripts/archive/eval_all_checkpoints_simpo_full.sh
#
# 自定义路径:
#   TRAIN_OUTPUT_DIR=dpo/outputs/train_lora_simpo_full \
#   EVAL_ROOT=dpo/outputs/eval_lora_simpo_full \
#   GPU_ID=0 bash dpo/scripts/archive/eval_all_checkpoints_simpo_full.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DPO_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"

DEFAULT_PYTHON="/opt/conda/envs/cjqsft/bin/python"
if [[ -x "${DEFAULT_PYTHON}" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

GPU_ID="${GPU_ID:-0}"
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-dpo/outputs/train_lora_simpo_full}"
EVAL_ROOT="${EVAL_ROOT:-dpo/outputs/eval_lora_simpo_full}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
FORCE="${FORCE:-0}"
BATCH_SIZE="${BATCH_SIZE:-8}"

LOG_DIR="${DPO_DIR}/log"
GPU_DIR="${DPO_DIR}/gpu"
mkdir -p "${LOG_DIR}" "${GPU_DIR}"

EVAL_LOG="${LOG_DIR}/eval_lora_simpo_full.log"
GPU_LOG="${GPU_DIR}/eval_lora_simpo_full.csv"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

cd "${PROJECT_ROOT}"

if [[ ! -d "${TRAIN_OUTPUT_DIR}" ]]; then
  echo "Training output dir not found: ${TRAIN_OUTPUT_DIR}" >&2
  exit 1
fi

mapfile -t CHECKPOINT_DIRS < <(
  ls -d "${TRAIN_OUTPUT_DIR}"/checkpoint-* 2>/dev/null | sort -V || true
)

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
  local base step
  base="$(basename "${ckpt_path}")"
  if [[ "${base}" =~ ^checkpoint-([0-9]+)$ ]]; then
    step="${BASH_REMATCH[1]}"
    if [[ -n "${LATEST_STEP}" && "${step}" == "${LATEST_STEP}" ]]; then
      echo "final"
    else
      echo "checkpoint_${step}"
    fi
  else
    echo "root"
  fi
}

{
  echo "============================================================"
  echo "$(date '+%Y-%m-%d %H:%M:%S') MBPP Eval — SimPO All Checkpoints"
  echo "  train dir  : ${TRAIN_OUTPUT_DIR}"
  echo "  eval root  : ${EVAL_ROOT}"
  echo "  checkpoints: ${#CHECKPOINT_DIRS[@]} (latest step ${LATEST_STEP} -> final)"
  echo "  skip done  : ${SKIP_EXISTING}  force: ${FORCE}"
  echo "============================================================"
} | tee -a "${EVAL_LOG}"

mkdir -p "${EVAL_ROOT}"
SUMMARY_FILE="${EVAL_ROOT}/all_checkpoints_summary.jsonl"
: > "${SUMMARY_FILE}.tmp"

run_count=0
skip_count=0
fail_count=0

append_summary() {
  local name="$1"
  local ckpt="$2"
  local status="$3"
  local metrics="$4"
  if [[ "${status}" == "failed" ]]; then
    echo "{\"name\":\"${name}\",\"model_path\":\"${ckpt}\",\"status\":\"failed\"}" >> "${SUMMARY_FILE}.tmp"
    return
  fi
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
    "status": "${status}",
}, ensure_ascii=False))
PY
}

# 评测期间记录 GPU 使用
bash "${SCRIPTS_DIR}/monitor_gpu_memory.sh" "${GPU_LOG}" 5 &
MONITOR_PID=$!
cleanup() {
  kill "${MONITOR_PID}" 2>/dev/null || true
  wait "${MONITOR_PID}" 2>/dev/null || true
}
trap cleanup EXIT

for ckpt in "${CHECKPOINT_DIRS[@]}"; do
  name="$(eval_name_for "${ckpt}")"
  out_dir="${EVAL_ROOT}/${name}"
  metrics="${out_dir}/mbpp_metrics.json"

  if [[ "${FORCE}" != "1" && "${SKIP_EXISTING}" == "1" && -f "${metrics}" ]]; then
    echo "[skip] ${name} — already evaluated (${metrics})" | tee -a "${EVAL_LOG}"
    skip_count=$((skip_count + 1))
    append_summary "${name}" "${ckpt}" "skipped_existing" "${metrics}"
    continue
  fi

  {
    echo ""
    echo ">>> Evaluating ${name}"
    echo "    model : ${ckpt}"
    echo "    output: ${out_dir}"
  } | tee -a "${EVAL_LOG}"

  if DPO_MODEL_PATH="${ckpt}" OUTPUT_DIR="${out_dir}" GPU_ID="${GPU_ID}" BATCH_SIZE="${BATCH_SIZE}" \
    bash "${SCRIPTS_DIR}/eval.sh" 2>&1 | tee -a "${EVAL_LOG}"; then
    run_count=$((run_count + 1))
    append_summary "${name}" "${ckpt}" "ok" "${metrics}"
  else
    fail_count=$((fail_count + 1))
    echo "[fail] ${name}" | tee -a "${EVAL_LOG}" >&2
    append_summary "${name}" "${ckpt}" "failed" ""
  fi
done

mv "${SUMMARY_FILE}.tmp" "${SUMMARY_FILE}"

{
  echo ""
  echo "============================================================"
  echo " Summary (${run_count} run, ${skip_count} skipped, ${fail_count} failed)"
  echo "  eval log : ${EVAL_LOG}"
  echo "  gpu log  : ${GPU_LOG}"
  echo "============================================================"
} | tee -a "${EVAL_LOG}"

"${PYTHON_BIN}" - <<PY | tee -a "${EVAL_LOG}"
import json
from pathlib import Path

rows = []
for line in Path("${SUMMARY_FILE}").read_text().splitlines():
    if line.strip():
        rows.append(json.loads(line))

def sort_key(r):
    name = r.get("name", "")
    if name == "final":
        return (1, 10**9)
    if name.startswith("checkpoint_"):
        return (0, int(name.split("_", 1)[1]))
    return (2, 0)

rows.sort(key=sort_key)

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

ok_rows = [r for r in rows if r.get("pass_at_1") is not None]
if ok_rows:
    best = max(ok_rows, key=lambda r: r["pass_at_1"])
    print("-" * 70)
    print(f"Best pass@1: {best['name']} = {best['pass_at_1']:.2%}")

print(f"\nFull summary: ${SUMMARY_FILE}")
PY

echo ""
echo "Compare with baselines:"
echo "  GRPO: rl/outputs/eval_lora_grpo_full/all_checkpoints_summary.jsonl"
echo "  SimPO (old): dpo/outputs/with/eval_lora_simpo/mbpp_metrics.json"
