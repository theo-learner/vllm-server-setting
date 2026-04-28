#!/bin/bash
# 04_coding.sh - 코딩 워크로드 (Tok/s 중심)
# 시나리오: 긴 입력(코드베이스 컨텍스트) + 긴 출력(코드 생성)
# 측정 목표: 출력 throughput이 충분한가 (cc-vault PRD 작성, 큰 함수 생성)

set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
source "${SCRIPT_DIR}/00_env.sh"

log "=== Scenario: coding (input=4096, output=4096) ==="

# 코딩은 상대적으로 동시성 낮은 환경
for c in 2 4 8 16; do
    run_vllm_bench "04-coding-c${c}" \
        --base-url "http://${VLLM_HOST}:${PRIMARY_PORT}" \
        --random-input-len 4096 \
        --random-output-len 4096 \
        --num-prompts $((c * 4)) \
        --max-concurrency "${c}" \
        --ignore-eos
    sleep 10  # 긴 출력이라 KV 회수 시간 더 줌
done

log "=== coding scenario done ==="
