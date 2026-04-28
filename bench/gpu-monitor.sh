#!/bin/bash
# GPU 사용률 시계열 기록
# 사용법:
#   터미널1: ./gpu-monitor.sh /tmp/gpu-trace.csv
#   터미널2: python3 benchmark.py ...
#   측정 끝나면 터미널1 Ctrl+C
#   분석: ./gpu-analyze.py /tmp/gpu-trace.csv

OUT="${1:-/tmp/gpu-trace.csv}"
INTERVAL="${2:-0.5}"  # 0.5초 간격

echo "timestamp,gpu_index,utilization_gpu,memory_used_mib,sm_clock_mhz,power_w,temp_c,throttle_reasons" > "$OUT"

echo "[gpu-monitor] writing to $OUT (every ${INTERVAL}s). Ctrl+C to stop."

while true; do
  TS=$(date +%s.%N)
  nvidia-smi \
    --query-gpu=index,utilization.gpu,memory.used,clocks.current.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active \
    --format=csv,noheader,nounits | \
  while IFS=, read -r idx util mem sm pwr temp throttle; do
    # 공백 제거
    idx=$(echo "$idx" | xargs)
    util=$(echo "$util" | xargs)
    mem=$(echo "$mem" | xargs)
    sm=$(echo "$sm" | xargs)
    pwr=$(echo "$pwr" | xargs)
    temp=$(echo "$temp" | xargs)
    throttle=$(echo "$throttle" | xargs | tr ',' ';')
    echo "$TS,$idx,$util,$mem,$sm,$pwr,$temp,$throttle" >> "$OUT"
  done
  sleep "$INTERVAL"
done
