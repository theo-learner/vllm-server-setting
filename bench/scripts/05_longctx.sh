#!/bin/bash
# 05_longctx.sh - Long context 워크로드
# 시나리오: 매우 긴 입력 (코드베이스 전체 분석)
# 측정 목표: prefill 단계가 dominant인 워크로드의 TTFT
#
# 주의: max-model-len을 65536로 운영 중이면 32K 입력까지만 가능.
#       131072 이상으로 설정한 경우에만 64K 시도.

set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
source "${SCRIPT_DIR}/00_env.sh"

log "=== Scenario: longctx (input=32K, output=2K) ==="

# 동시성 낮음 (긴 입력은 GPU 메모리 빨리 점유)
for c in 1 2 4; do
    run_vllm_bench "05-longctx-32k-c${c}" \
        --base-url "http://${VLLM_HOST}:${PRIMARY_PORT}" \
        --random-input-len 32768 \
        --random-output-len 2048 \
        --num-prompts $((c * 2)) \
        --max-concurrency "${c}" \
        --ignore-eos
    sleep 15
done

log "=== longctx scenario done ==="
log "Note: max-model-len이 131072 이상이면 input-len 65536으로 추가 측정 권장"
