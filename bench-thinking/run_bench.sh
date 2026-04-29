#!/bin/bash
# 10-thinking 벤치마크 실행 스크립트
#
# 사용 예시:
#   ./run_bench.sh                    # 기본 (port 8000, thinking on, c=1,2,4,8)
#   ./run_bench.sh --diagnostic       # 진단만 (1분 미만)
#   ./run_bench.sh --ab               # thinking on/off A/B 비교
#   ./run_bench.sh --port 8001        # 다른 GPU instance

set -euo pipefail

PORT=8000
MODEL="Qwen/Qwen3.6-35B-A3B"
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --port)
            PORT=$2
            shift 2
            ;;
        --model)
            MODEL=$2
            shift 2
            ;;
        --diagnostic)
            EXTRA_ARGS="$EXTRA_ARGS --diagnostic"
            shift
            ;;
        --ab)
            EXTRA_ARGS="$EXTRA_ARGS --ab-compare"
            shift
            ;;
        --concurrency)
            EXTRA_ARGS="$EXTRA_ARGS --concurrency $2"
            shift 2
            ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
    esac
done

# aiohttp 의존성 확인
if ! python3 -c "import aiohttp" 2>/dev/null; then
    echo "aiohttp 미설치. 설치 중..."
    if command -v pipx &> /dev/null; then
        # pipx venv 활용 (PEP 668 호환)
        python3 -m venv ~/bench-venv 2>/dev/null || true
        source ~/bench-venv/bin/activate
        pip install aiohttp
    else
        echo "ERROR: pipx 또는 venv가 필요. 다음 중 하나 실행:"
        echo "  python3 -m venv ~/bench-venv && source ~/bench-venv/bin/activate && pip install aiohttp"
        exit 1
    fi
fi

# 헬스체크
echo "1. vLLM 헬스체크 (port $PORT)..."
if ! curl -s -f -o /dev/null "http://localhost:$PORT/health"; then
    echo "ERROR: http://localhost:$PORT/health 응답 실패"
    echo "  docker compose ps 로 컨테이너 상태 확인하세요."
    exit 1
fi
echo "  OK"

# 벤치마크 실행
echo ""
echo "2. 벤치마크 실행..."
python3 bench_thinking.py \
    --base-url "http://localhost:$PORT" \
    --model "$MODEL" \
    $EXTRA_ARGS
