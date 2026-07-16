#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-gpu_memory_log.csv}"
INTERVAL="${2:-5}"

mkdir -p "$(dirname "$OUT")"
echo "timestamp,index,memory_used_MiB,memory_total_MiB,memory_free_MiB,gpu_util_pct,temperature_c" > "$OUT"

trap 'exit 0' INT TERM

while true; do
  ts="$(date '+%Y-%m-%d %H:%M:%S')"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu \
      --format=csv,noheader,nounits 2>/dev/null | while IFS=, read -r idx used total free util temp; do
        echo "$ts,$idx,$used,$total,$free,$util,$temp"
      done >> "$OUT"
  else
    echo "$ts,NA,NA,NA,NA,NA,NA" >> "$OUT"
  fi
  sleep "$INTERVAL"
done
