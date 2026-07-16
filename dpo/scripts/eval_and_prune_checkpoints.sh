#!/usr/bin/env bash
# 逐个评测 checkpoint，保存全部评测结果，仅保留 pass@1 最高的 checkpoint（其余立即删除）。
#
# 用法（已有 checkpoint，批量处理）:
#   METHOD=dpo_full GPU_ID=0 bash dpo/scripts/eval_and_prune_checkpoints.sh
#
# 自定义目录:
#   TRAIN_OUTPUT_DIR=dpo/outputs/train_full_dpo_full \
#   EVAL_ROOT=dpo/outputs/eval_full_dpo_full \
#   RUN_NAME=train_full_dpo_full \
#   GPU_ID=0 bash dpo/scripts/eval_and_prune_checkpoints.sh
#
# 训练期间后台监控（由 train_and_eval_method_prune.sh 调用）:
#   MODE=watch TRAIN_OUTPUT_DIR=... EVAL_ROOT=... RUN_NAME=... \
#   bash dpo/scripts/eval_and_prune_checkpoints.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${DPO_DIR}/.." && pwd)"

# shellcheck source=lib_method_full.sh
source "${SCRIPT_DIR}/lib_method_full.sh"

DEFAULT_PYTHON="/opt/conda/envs/cjqsft/bin/python"
if [[ -x "${DEFAULT_PYTHON}" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

MODE="${MODE:-batch}"   # batch | watch
METHOD="${METHOD:-}"
if [[ -n "${METHOD}" ]]; then
  resolve_method "${METHOD}"
  TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${METHOD_OUTPUT_DIR}}"
  EVAL_ROOT="${EVAL_ROOT:-${METHOD_EVAL_ROOT}}"
  RUN_NAME="${RUN_NAME:-${METHOD_RUN_NAME}}"
fi

TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:?TRAIN_OUTPUT_DIR or METHOD is required}"
EVAL_ROOT="${EVAL_ROOT:?EVAL_ROOT is required}"
RUN_NAME="${RUN_NAME:?RUN_NAME is required}"

GPU_ID="${GPU_ID:-0}"
BATCH_SIZE="${BATCH_SIZE:-8}"
FORCE="${FORCE:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
METRIC="${METRIC:-pass_at_1}"
POLL_INTERVAL="${POLL_INTERVAL:-20}"
STABLE_SECONDS="${STABLE_SECONDS:-15}"
# 若设置，则只评测 step <= MAX_EVAL_STEP 的 checkpoint（更大的仅跳过并删除）
MAX_EVAL_STEP="${MAX_EVAL_STEP:-}"
DONE_MARKER="${TRAIN_OUTPUT_DIR}/.training_done"

LOG_DIR="${DPO_DIR}/log/full"
GPU_DIR="${DPO_DIR}/gpu/full"
mkdir -p "${LOG_DIR}" "${GPU_DIR}" "${EVAL_ROOT}"

EVAL_LOG="${LOG_DIR}/eval_prune_${RUN_NAME}.log"
GPU_LOG="${GPU_DIR}/eval_prune_${RUN_NAME}.csv"
STATE_FILE="${EVAL_ROOT}/.prune_state.env"
SUMMARY_FILE="${EVAL_ROOT}/all_checkpoints_summary.jsonl"
BEST_MANIFEST="${EVAL_ROOT}/best_checkpoint.json"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

cd "${PROJECT_ROOT}"

log_msg() {
  echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "${EVAL_LOG}"
}

checkpoint_step() {
  local base="$1"
  if [[ "${base}" =~ ^checkpoint-([0-9]+)$ ]]; then
    echo "${BASH_REMATCH[1]}"
  else
    echo ""
  fi
}

checkpoint_complete() {
  local ckpt="$1"
  [[ -d "${ckpt}" ]] || return 1
  if [[ -f "${ckpt}/adapter_config.json" ]]; then
    [[ -f "${ckpt}/adapter_model.safetensors" || -f "${ckpt}/adapter_model.bin" ]]
    return $?
  fi
  if [[ -f "${ckpt}/config.json" ]]; then
    if [[ -f "${ckpt}/model.safetensors" ]]; then
      local sz
      sz="$(stat -c%s "${ckpt}/model.safetensors" 2>/dev/null || echo 0)"
      # Full Qwen2-0.5B ~1.1GB+ ; incomplete saves on this project were ~1.8GB borderline
      [[ "${sz}" -gt 500000000 ]]
      return $?
    fi
    [[ -f "${ckpt}/pytorch_model.bin" ]]
    return $?
  fi
  return 1
}

load_state() {
  BEST_CKPT=""
  BEST_SCORE="-1"
  BEST_NAME=""
  PROCESSED_STEPS=""
  if [[ "${FORCE}" == "1" ]]; then
    rm -f "${STATE_FILE}"
  elif [[ -f "${STATE_FILE}" ]]; then
    # shellcheck source=/dev/null
    source "${STATE_FILE}"
  fi
}

save_state() {
  cat > "${STATE_FILE}" <<EOF
BEST_CKPT="${BEST_CKPT}"
BEST_SCORE="${BEST_SCORE}"
BEST_NAME="${BEST_NAME}"
PROCESSED_STEPS="${PROCESSED_STEPS}"
EOF
}

is_processed() {
  local step="$1"
  [[ " ${PROCESSED_STEPS} " == *" ${step} "* ]]
}

mark_processed() {
  local step="$1"
  if ! is_processed "${step}"; then
    PROCESSED_STEPS="${PROCESSED_STEPS} ${step}"
  fi
}

# 超过 MAX_EVAL_STEP 的 checkpoint：不评测、标记已处理，并删盘省空间
skip_beyond_max_eval() {
  local ckpt="$1"
  local step="$2"
  if [[ -z "${MAX_EVAL_STEP}" ]]; then
    return 1
  fi
  if [[ "${step}" -le "${MAX_EVAL_STEP}" ]]; then
    return 1
  fi
  log_msg "[skip eval] checkpoint-${step} > MAX_EVAL_STEP=${MAX_EVAL_STEP}"
  if [[ -d "${ckpt}" ]]; then
    log_msg "Removing unevaluated checkpoint: ${ckpt}"
    rm -rf "${ckpt}"
  fi
  mark_processed "${step}"
  save_state
  return 0
}

read_metric() {
  local metrics="$1"
  "${PYTHON_BIN}" - <<PY
import json
from pathlib import Path
p = Path("${metrics}")
if not p.exists():
    print("")
    raise SystemExit(0)
m = json.loads(p.read_text())
v = m.get("${METRIC}")
print("" if v is None else v)
PY
}

append_summary() {
  local name="$1"
  local ckpt="$2"
  local status="$3"
  local metrics="$4"
  local kept="${5:-0}"
  if [[ "${status}" == "failed" || -z "${metrics}" || ! -f "${metrics}" ]]; then
    echo "{\"name\":\"${name}\",\"model_path\":\"${ckpt}\",\"status\":\"${status}\",\"kept\":${kept}}" >> "${SUMMARY_FILE}"
    return
  fi
  "${PYTHON_BIN}" - <<PY >> "${SUMMARY_FILE}"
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
    "kept": ${kept},
}, ensure_ascii=False))
PY
}

write_best_manifest() {
  "${PYTHON_BIN}" - <<PY > "${BEST_MANIFEST}"
import json
from pathlib import Path

summary = Path("${SUMMARY_FILE}")
rows = []
if summary.exists():
    for line in summary.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))

best = {
    "run_name": "${RUN_NAME}",
    "metric": "${METRIC}",
    "best_checkpoint": "${BEST_CKPT}",
    "best_name": "${BEST_NAME}",
    "best_score": float("${BEST_SCORE}") if "${BEST_SCORE}" not in ("", "-1") else None,
    "train_output_dir": "${TRAIN_OUTPUT_DIR}",
    "eval_root": "${EVAL_ROOT}",
}
if rows:
    ok = [r for r in rows if r.get("pass_at_1") is not None]
    if ok:
        top = max(ok, key=lambda r: r["pass_at_1"])
        best["best_name"] = top.get("name")
        best["best_score"] = top.get("pass_at_1")
        best["best_metrics"] = top
print(json.dumps(best, ensure_ascii=False, indent=2))
PY
}

eval_one_checkpoint() {
  local ckpt="$1"
  local step="$2"
  local name="checkpoint_${step}"
  local out_dir="${EVAL_ROOT}/${name}"
  local metrics="${out_dir}/mbpp_metrics.json"

  log_msg ">>> Evaluating ${name} (${ckpt})"

  if [[ "${FORCE}" != "1" && "${SKIP_EXISTING}" == "1" && -f "${metrics}" ]]; then
    log_msg "[skip eval] ${name} — using existing ${metrics}"
  else
    mkdir -p "${out_dir}"
    if ! DPO_MODEL_PATH="${ckpt}" OUTPUT_DIR="${out_dir}" GPU_ID="${GPU_ID}" BATCH_SIZE="${BATCH_SIZE}" \
      bash "${SCRIPT_DIR}/eval.sh" >> "${EVAL_LOG}" 2>&1; then
      log_msg "[fail] eval ${name}"
      append_summary "${name}" "${ckpt}" "failed" "" 0
      mark_processed "${step}"
      save_state
      return 1
    fi
  fi

  local score
  score="$(read_metric "${metrics}")"
  if [[ -z "${score}" ]]; then
    log_msg "[fail] no ${METRIC} in ${metrics}"
    append_summary "${name}" "${ckpt}" "failed" "${metrics}" 0
    mark_processed "${step}"
    save_state
    return 1
  fi

  log_msg "${name} ${METRIC}=${score}"

  local keep_this=0
  if "${PYTHON_BIN}" - <<PY
best = "${BEST_SCORE}"
cur = float("${score}")
import math
if best in ("", "-1"):
    raise SystemExit(0)
raise SystemExit(0 if cur > float(best) else 1)
PY
  then
    keep_this=1
    if [[ -n "${BEST_CKPT}" && -d "${BEST_CKPT}" && "${BEST_CKPT}" != "${ckpt}" ]]; then
      log_msg "Removing previous best checkpoint: ${BEST_CKPT} (${BEST_NAME}, ${METRIC}=${BEST_SCORE})"
      rm -rf "${BEST_CKPT}"
    fi
    BEST_CKPT="${ckpt}"
    BEST_SCORE="${score}"
    BEST_NAME="${name}"
    log_msg "New best: ${name} (${METRIC}=${score})"
  else
    log_msg "Removing worse checkpoint: ${ckpt} (${METRIC}=${score} <= ${BEST_SCORE})"
    rm -rf "${ckpt}"
  fi

  append_summary "${name}" "${ckpt}" "ok" "${metrics}" "${keep_this}"
  mark_processed "${step}"
  save_state
  return 0
}

checkpoint_stable() {
  local ckpt="$1"
  local marker="${ckpt}/.eval_prune_stable"
  if [[ ! -f "${ckpt}/trainer_state.json" && ! -f "${ckpt}/adapter_config.json" && ! -f "${ckpt}/config.json" ]]; then
    return 1
  fi
  local now_mtime
  now_mtime="$(stat -c %Y "${ckpt}" 2>/dev/null || echo 0)"
  sleep "${STABLE_SECONDS}"
  local later_mtime
  later_mtime="$(stat -c %Y "${ckpt}" 2>/dev/null || echo 0)"
  [[ "${now_mtime}" == "${later_mtime}" ]]
}

list_checkpoints() {
  ls -d "${TRAIN_OUTPUT_DIR}"/checkpoint-* 2>/dev/null | sort -V || true
}

finalize_best_link() {
  if [[ -z "${BEST_CKPT}" || ! -d "${BEST_CKPT}" ]]; then
    log_msg "[warn] No best checkpoint retained"
    write_best_manifest
    return
  fi

  local best_link="${TRAIN_OUTPUT_DIR}/checkpoint-best"
  rm -f "${best_link}"
  ln -sfn "$(basename "${BEST_CKPT}")" "${best_link}"

  local best_eval="${EVAL_ROOT}/best"
  local src_eval="${EVAL_ROOT}/${BEST_NAME}"
  rm -rf "${best_eval}"
  if [[ -d "${src_eval}" ]]; then
    cp -a "${src_eval}" "${best_eval}"
  fi

  write_best_manifest
  log_msg "Best checkpoint kept: ${BEST_CKPT} (${BEST_NAME}, ${METRIC}=${BEST_SCORE})"
  log_msg "Symlink: ${best_link}"
  log_msg "Best eval: ${best_eval}"
  log_msg "Manifest: ${BEST_MANIFEST}"
}

run_batch() {
  if [[ "${FORCE}" == "1" ]]; then
    : > "${SUMMARY_FILE}"
  elif [[ ! -f "${SUMMARY_FILE}" ]]; then
    : > "${SUMMARY_FILE}"
  fi

  mapfile -t CHECKPOINTS < <(list_checkpoints)
  if [[ ${#CHECKPOINTS[@]} -eq 0 ]]; then
    log_msg "No checkpoints under ${TRAIN_OUTPUT_DIR}"
    exit 1
  fi

  log_msg "Batch eval+prune: ${#CHECKPOINTS[@]} checkpoint(s)"

  for ckpt in "${CHECKPOINTS[@]}"; do
    local step
    step="$(checkpoint_step "$(basename "${ckpt}")")"
    [[ -n "${step}" ]] || continue
    if is_processed "${step}"; then
      log_msg "[skip processed] checkpoint-${step}"
      continue
    fi
    if skip_beyond_max_eval "${ckpt}" "${step}"; then
      continue
    fi
    if ! checkpoint_complete "${ckpt}"; then
      log_msg "[skip incomplete] ${ckpt}"
      mark_processed "${step}"
      save_state
      continue
    fi
    eval_one_checkpoint "${ckpt}" "${step}" || true
  done

  finalize_best_link
  print_summary_table
}

run_watch() {
  load_state
  touch "${EVAL_LOG}"
  log_msg "Watch mode: polling ${TRAIN_OUTPUT_DIR} every ${POLL_INTERVAL}s"
  if [[ -n "${MAX_EVAL_STEP}" ]]; then
    log_msg "  max_eval_step: ${MAX_EVAL_STEP} (later checkpoints skipped)"
  fi

  while true; do
    mapfile -t CHECKPOINTS < <(list_checkpoints)
    for ckpt in "${CHECKPOINTS[@]}"; do
      local step
      step="$(checkpoint_step "$(basename "${ckpt}")")"
      [[ -n "${step}" ]] || continue
      is_processed "${step}" && continue
      if skip_beyond_max_eval "${ckpt}" "${step}"; then
        continue
      fi
      checkpoint_complete "${ckpt}" || continue
      checkpoint_stable "${ckpt}" || continue
      eval_one_checkpoint "${ckpt}" "${step}" || true
    done

    if [[ -f "${DONE_MARKER}" ]]; then
      # One final pass for late saves
      mapfile -t CHECKPOINTS < <(list_checkpoints)
      local pending=0
      for ckpt in "${CHECKPOINTS[@]}"; do
        local step
        step="$(checkpoint_step "$(basename "${ckpt}")")"
        [[ -n "${step}" ]] || continue
        if is_processed "${step}"; then
          continue
        fi
        if skip_beyond_max_eval "${ckpt}" "${step}"; then
          continue
        fi
        if checkpoint_complete "${ckpt}"; then
          pending=1
          eval_one_checkpoint "${ckpt}" "${step}" || true
        fi
      done
      if [[ "${pending}" -eq 0 ]]; then
        break
      fi
    fi
    sleep "${POLL_INTERVAL}"
  done

  finalize_best_link
  print_summary_table
}

print_summary_table() {
  "${PYTHON_BIN}" - <<PY | tee -a "${EVAL_LOG}"
import json
from pathlib import Path

summary = Path("${SUMMARY_FILE}")
if not summary.exists():
    print("No summary written.")
    raise SystemExit(0)

rows = [json.loads(l) for l in summary.read_text().splitlines() if l.strip()]

def sort_key(r):
    n = r.get("name", "")
    if n.startswith("checkpoint_"):
        return int(n.split("_", 1)[1])
    return 10**9

rows.sort(key=sort_key)
print(f"{'checkpoint':<18} {'pass@1':>8} {'syntax':>8} {'kept':>5}  status")
print("-" * 55)
for r in rows:
    p1 = r.get("pass_at_1")
    syn = r.get("syntax_pass_rate")
    kept = "yes" if r.get("kept") else "no"
    p1s = f"{p1:>7.2%}" if p1 is not None else f"{'—':>8}"
    syns = f"{syn:>7.2%}" if syn is not None else f"{'—':>8}"
    print(f"{r.get('name','?'):<18} {p1s} {syns} {kept:>5}  {r.get('status','')}")

ok = [r for r in rows if r.get("pass_at_1") is not None]
if ok:
    b = max(ok, key=lambda r: r["pass_at_1"])
    print("-" * 55)
    print(f"Best: {b.get('name')} pass@1={b['pass_at_1']:.2%} kept={'yes' if b.get('kept') else 'no'}")
print(f"Summary: ${SUMMARY_FILE}")
print(f"Manifest: ${BEST_MANIFEST}")
PY
}

# GPU monitor
bash "${SCRIPT_DIR}/monitor_gpu_memory.sh" "${GPU_LOG}" 5 &
MONITOR_PID=$!
cleanup() {
  kill "${MONITOR_PID}" 2>/dev/null || true
  wait "${MONITOR_PID}" 2>/dev/null || true
}
trap cleanup EXIT

mkdir -p "${TRAIN_OUTPUT_DIR}" "${EVAL_ROOT}"

{
  echo "============================================================"
  log_msg "Eval+Prune (${MODE}) — ${RUN_NAME}"
  log_msg "  train dir : ${TRAIN_OUTPUT_DIR}"
  log_msg "  eval root : ${EVAL_ROOT}"
  log_msg "  metric    : ${METRIC}"
  log_msg "  max_eval  : ${MAX_EVAL_STEP:-none}"
  log_msg "  eval log  : ${EVAL_LOG}"
  log_msg "  gpu log   : ${GPU_LOG}"
  echo "============================================================"
} >> "${EVAL_LOG}"

load_state

if [[ "${MODE}" == "watch" ]]; then
  if [[ ! -f "${SUMMARY_FILE}" ]]; then
    : > "${SUMMARY_FILE}"
  fi
  run_watch
else
  run_batch
fi
