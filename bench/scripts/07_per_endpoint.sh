#!/bin/bash
# 07_per_endpoint.sh - 4개 endpoint 각각 단독 측정
# 측정 목표: GPU 0,1,2,3 인스턴스 간 성능 편차 확인
# 동일 GPU 모델이지만 PCIe 거리, 토폴로지로 미세 차이 발생 가능
# 4개 결과가 비슷하면 정상, 한 개가 튀면 해당 GPU 문제 의심

set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
source "${SCRIPT_DIR}/00_env.sh"

log "=== Scenario: per-endpoint (4 GPUs individually) ==="

# 각 endpoint에 동일한 워크로드 실행
for i in "${!VLLM_PORTS[@]}"; do
    port="${VLLM_PORTS[$i]}"
    log "Testing GPU ${i} (port ${port})..."
    run_vllm_bench "07-gpu${i}-port${port}" \
        --base-url "http://${VLLM_HOST}:${port}" \
        --random-input-len 1024 \
        --random-output-len 256 \
        --num-prompts 100 \
        --max-concurrency 16 \
        --ignore-eos
    sleep 5
done

log "=== per-endpoint scenario done ==="
log "결과 비교: 4 endpoint 간 mean_ttft / output_throughput 편차가 5% 이내면 정상"
