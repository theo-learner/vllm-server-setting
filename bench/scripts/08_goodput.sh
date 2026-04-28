#!/bin/bash
# 08_goodput.sh - SLO goodput 측정
# 측정 목표: 정의된 SLO를 만족하는 요청 비율
# 운영 SLO 예시:
#   - 채팅: P90 TTFT < 1초, P90 TPOT < 50ms
#   - 코딩: P90 TTFT < 3초, P90 TPOT < 100ms
#
# request-rate를 점진적으로 올려서 SLO 깨지는 지점(saturation point) 찾기

set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
source "${SCRIPT_DIR}/00_env.sh"

log "=== Scenario: goodput (SLO check) ==="

# 채팅 SLO: TTFT 1초, TPOT 50ms
log "--- Chat SLO: TTFT<1000ms, TPOT<50ms ---"
for rate in 5 10 20 40 80; do
    run_vllm_bench "08-goodput-chat-rate${rate}" \
        --base-url "http://${VLLM_HOST}:${PRIMARY_PORT}" \
        --random-input-len 512 \
        --random-output-len 128 \
        --num-prompts 200 \
        --request-rate "${rate}" \
        --max-concurrency 64 \
        --goodput ttft:1000 tpot:50 \
        --ignore-eos
    sleep 5
done

# 코딩 SLO: TTFT 3초, TPOT 100ms
log "--- Coding SLO: TTFT<3000ms, TPOT<100ms ---"
for rate in 1 2 4 8; do
    run_vllm_bench "08-goodput-coding-rate${rate}" \
        --base-url "http://${VLLM_HOST}:${PRIMARY_PORT}" \
        --random-input-len 4096 \
        --random-output-len 4096 \
        --num-prompts 50 \
        --request-rate "${rate}" \
        --max-concurrency 16 \
        --goodput ttft:3000 tpot:100 \
        --ignore-eos
    sleep 10
done

log "=== goodput scenario done ==="
log "saturation point: goodput이 80% 미만으로 떨어지는 첫 rate"
