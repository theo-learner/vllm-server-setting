#!/bin/bash
# 07_per_endpoint.sh - 4 endpoint 각각 자신의 컨테이너에서 측정 (self-test)
# 측정 목표: GPU 0,1,2,3 인스턴스 간 성능 편차 확인
#
# 변경 이력 (2026-04-28): 컨테이너 간 네트워크 격리로 BENCH_CONTAINER가
# 다른 컨테이너의 localhost를 도달 못하는 문제 해결.
# 각 GPU 컨테이너에서 자기 자신(localhost:8000)을 측정하는 self-test 방식.

set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
source "${SCRIPT_DIR}/00_env.sh"

log "=== Scenario: per-endpoint (4 GPUs individually, self-test) ==="

for i in "${!VLLM_PORTS[@]}"; do
    port="${VLLM_PORTS[$i]}"
    container="vllm-qwen36-gpu${i}"
    result_name="07-gpu${i}-port${port}"

    log "Testing GPU ${i} via ${container} (self-test on internal :8000)..."

    docker exec "${container}" "${VLLM_BIN}" bench serve \
        --backend openai-chat \
        --base-url "http://localhost:8000" \
        --endpoint /v1/chat/completions \
        --model "${MODEL_REPO}" \
        --dataset-name random \
        --random-input-len 1024 \
        --random-output-len 256 \
        --num-prompts 100 \
        --max-concurrency 16 \
        --percentile-metrics "${PERCENTILE_METRICS}" \
        --metric-percentiles "${METRIC_PERCENTILES}" \
        --save-result \
        --result-dir /workspace \
        --result-filename "${result_name}.json" \
        --ignore-eos

    docker cp "${container}:/workspace/${result_name}.json" \
        "${RESULTS_DIR}/${result_name}.json"
    sleep 5
done

log "=== per-endpoint scenario done ==="
log "결과 비교: 4 endpoint 간 mean_ttft / output_throughput 편차가 5% 이내면 정상"
