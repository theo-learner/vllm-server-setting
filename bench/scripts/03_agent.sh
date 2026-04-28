#!/bin/bash
# 03_agent.sh - 에이전트 워크로드
# 시나리오: 중간 입력(시스템 프롬프트+컨텍스트) + 중간 출력
# 측정 목표: OpenClaw, SentinAI 같은 multi-agent 환경의 실제 성능

set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
source "${SCRIPT_DIR}/00_env.sh"

log "=== Scenario: agent (input=2048, output=512) ==="

for c in 4 8 16 32; do
    run_vllm_bench "03-agent-c${c}" \
        --base-url "http://${VLLM_HOST}:${PRIMARY_PORT}" \
        --random-input-len 2048 \
        --random-output-len 512 \
        --num-prompts $((c * 8)) \
        --max-concurrency "${c}" \
        --ignore-eos
    sleep 5
done

log "=== agent scenario done ==="
