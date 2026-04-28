#!/bin/bash
# 06_gateway.sh - LiteLLM 게이트웨이 경유 측정
# 시나리오: 실제 사용자 경로 (api.ai.tokamak.network 경유)
# 측정 목표: 게이트웨이 라우팅 오버헤드 + 4 endpoint 분산 효과
#
# 직접 호출(02_chat) 대비 차이 = 게이트웨이 비용
# concurrency 16 이상에서 직접 호출보다 빨라야 라우팅이 의미 있음

set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
source "${SCRIPT_DIR}/00_env.sh"

if [ -z "${LITELLM_API_KEY:-}" ]; then
    log "ERROR: LITELLM_API_KEY 환경변수 필요"
    log "  export LITELLM_API_KEY=sk-..."
    exit 1
fi

log "=== Scenario: gateway (api.ai.tokamak.network) ==="

# vllm bench는 컨테이너 안에서 실행되지만 외부 게이트웨이도 도달 가능해야 함
# (게이트웨이가 컨테이너 네트워크에서 보이는지 먼저 확인)
docker exec "${BENCH_CONTAINER}" curl -s -o /dev/null -w "%{http_code}\n" \
    "${GATEWAY_URL}/health" 2>/dev/null || \
    log "WARN: 컨테이너에서 게이트웨이 도달 확인 필요"

# 채팅 워크로드를 게이트웨이로 측정
for c in 8 16 32 64; do
    log "Running gateway benchmark c=${c}..."
    docker exec -e LITELLM_API_KEY="${LITELLM_API_KEY}" "${BENCH_CONTAINER}" \
        "${VLLM_BIN}" bench serve \
        --backend openai-chat \
        --base-url "${GATEWAY_URL}" \
        --endpoint /v1/chat/completions \
        --model "${GATEWAY_MODEL_NAME}" \
        --dataset-name random \
        --random-input-len 512 \
        --random-output-len 128 \
        --num-prompts $((c * 10)) \
        --max-concurrency "${c}" \
        --percentile-metrics "${PERCENTILE_METRICS}" \
        --metric-percentiles "${METRIC_PERCENTILES}" \
        --save-result \
        --result-dir /workspace \
        --result-filename "06-gateway-c${c}.json" \
        --header "Authorization: Bearer ${LITELLM_API_KEY}" \
        --ignore-eos

    docker cp "${BENCH_CONTAINER}:/workspace/06-gateway-c${c}.json" \
        "${RESULTS_DIR}/06-gateway-c${c}.json"
    sleep 5
done

log "=== gateway scenario done ==="
log "직접 호출(02-chat-c*)과 비교: python3 scripts/compare.py ${RESULTS_DIR}"
