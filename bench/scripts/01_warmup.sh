#!/bin/bash
# 01_warmup.sh - 워밍업
# 측정 전에 모델 페이지 캐시 + CUDA graph + JIT 컴파일을 워밍업한다.
# 첫 측정이 항상 느린 문제를 회피.

set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
source "${SCRIPT_DIR}/00_env.sh"

log "=== Warmup phase ==="

# 1. 헬스체크
for p in "${VLLM_PORTS[@]}"; do
    code=$(curl -s -o /dev/null -w "%{http_code}" "http://${VLLM_HOST}:${p}/health")
    if [ "${code}" != "200" ]; then
        log "ERROR: port ${p} returned HTTP ${code}. 컨테이너 상태 확인 필요."
        exit 1
    fi
    log "port ${p}: healthy"
done

# 2. 각 endpoint에 짧은 요청 10개씩 보내 워밍업
for p in "${VLLM_PORTS[@]}"; do
    log "Warming up port ${p}..."
    for i in $(seq 1 10); do
        curl -s "http://${VLLM_HOST}:${p}/v1/chat/completions" \
            -H "Content-Type: application/json" \
            -d "{
                \"model\": \"${MODEL_REPO}\",
                \"messages\": [{\"role\": \"user\", \"content\": \"Say hi in one word.\"}],
                \"max_tokens\": 16,
                \"chat_template_kwargs\": {\"enable_thinking\": false}
            }" > /dev/null
    done
done

# 3. 작은 벤치 1회 실행 (CUDA graph 캐시 채우기)
log "Running mini benchmark for CUDA graph warmup..."
run_vllm_bench "00-warmup" \
    --base-url "http://${VLLM_HOST}:${PRIMARY_PORT}" \
    --random-input-len 256 \
    --random-output-len 64 \
    --num-prompts 20 \
    --max-concurrency 4

log "=== Warmup complete ==="
