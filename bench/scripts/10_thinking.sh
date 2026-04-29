#!/bin/bash
# 10_thinking.sh - thinking 모드 활성 상태 측정
# 실제 reasoning 워크로드의 TTFT/Tok/s 측정

set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
source "${SCRIPT_DIR}/00_env.sh"

log "=== Scenario: thinking mode (reasoning enabled) ==="

# 수학/코딩 reasoning 트리거하는 prompt 사용
# random 데이터셋 대신 sharegpt 또는 직접 prompt
for c in 1 2 4 8; do
    run_vllm_bench "10-thinking-c${c}" \
        --base-url "http://${VLLM_HOST}:${PRIMARY_PORT}" \
        --random-input-len 512 \
        --random-output-len 4096 \
        --num-prompts $((c * 4)) \
        --max-concurrency "${c}"
        # ↑ --ignore-eos 제거. thinking이 자연스럽게 종료되도록
        # 입력은 짧지만 출력 토큰 budget을 크게 잡음 (thinking + answer)
    sleep 10
done

log "=== thinking scenario done ==="
log "주의: reasoning 켠 상태라 TTFT는 thinking 끝난 후의 'answer 시작 시간'이 됨"
