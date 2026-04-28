#!/bin/bash
# 02_chat.sh - 채팅 워크로드 (TTFT 중심)
# 시나리오: 짧은 입출력, 다수 동시 사용자
# 측정 목표: P50/P99 TTFT가 사용자 체감 지연 한계(<1초) 안에 드는지

set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
source "${SCRIPT_DIR}/00_env.sh"

log "=== Scenario: chat (input=512, output=128) ==="

# 동시성 sweep: 8 → 16 → 32 → 64
for c in 8 16 32 64; do
    run_vllm_bench "02-chat-c${c}" \
        --base-url "http://${VLLM_HOST}:${PRIMARY_PORT}" \
        --random-input-len 512 \
        --random-output-len 128 \
        --num-prompts $((c * 10)) \
        --max-concurrency "${c}" \
        --ignore-eos
    sleep 5  # KV 캐시 회수 시간
done

log "=== chat scenario done ==="
