#!/bin/bash
# 00_env.sh - 공통 환경변수 정의
# 모든 벤치마크 스크립트가 이 파일을 source 한다.

# ----- 모델 정보 -----
export MODEL_REPO="Qwen/Qwen3.6-35B-A3B"
export MODEL_SHORT="qwen36"
export GATEWAY_MODEL_NAME="qwen3.6-35b-a3b"   # LiteLLM에 등록된 이름

# ----- 엔드포인트 -----
export VLLM_HOST="localhost"
export VLLM_PORTS=(8000 8001 8002 8003)        # TP=1 × 4
export PRIMARY_PORT="8000"                      # 단일 시나리오 시 사용 포트
export GATEWAY_URL="https://api.ai.tokamak.network"

# ----- 컨테이너 정보 -----
# vllm bench serve를 컨테이너 안에서 실행 (vLLM 이미 설치됨)
export BENCH_CONTAINER="vllm-${MODEL_SHORT}-gpu0"
export VLLM_BIN="/vllm-env/bin/vllm"

# ----- 결과 저장 -----
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export BENCH_ROOT="$( cd "${SCRIPT_DIR}/.." && pwd )"
export RUN_TS="${RUN_TS:-$(date +%Y%m%d-%H%M%S)}"
export RESULTS_DIR="${BENCH_ROOT}/results/${RUN_TS}"
mkdir -p "${RESULTS_DIR}"

# ----- 공통 측정 옵션 -----
export PERCENTILE_METRICS="ttft,tpot,itl,e2el"
export METRIC_PERCENTILES="50,90,99"

# ----- 헬퍼 함수 -----
log() { echo "[$(date +%H:%M:%S)] $*"; }

run_vllm_bench() {
    # 컨테이너 안에서 vllm bench serve 실행
    # 사용: run_vllm_bench <result-name> <추가 인자들...>
    local result_name="$1"
    shift
    log "Running: ${result_name}"
    docker exec "${BENCH_CONTAINER}" "${VLLM_BIN}" bench serve \
        --backend openai-chat \
        --endpoint /v1/chat/completions \
        --model "${MODEL_REPO}" \
        --dataset-name random \
        --percentile-metrics "${PERCENTILE_METRICS}" \
        --metric-percentiles "${METRIC_PERCENTILES}" \
        --save-result \
        --result-dir /workspace \
        --result-filename "${result_name}.json" \
        "$@"

    # 컨테이너에서 호스트로 결과 복사
    docker cp "${BENCH_CONTAINER}:/workspace/${result_name}.json" \
        "${RESULTS_DIR}/${result_name}.json" 2>/dev/null || true
    log "Saved: ${RESULTS_DIR}/${result_name}.json"
}

# bench 디렉토리를 컨테이너 /workspace에 마운트하지 않은 경우를 대비해
# 결과 디렉토리 보장
docker exec "${BENCH_CONTAINER}" mkdir -p /workspace 2>/dev/null || true

log "Environment loaded. RUN_TS=${RUN_TS}"
log "Results dir: ${RESULTS_DIR}"
