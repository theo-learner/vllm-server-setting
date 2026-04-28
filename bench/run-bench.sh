#!/bin/bash
# Qwen3.6-35B-A3B 벤치마크 실행 래퍼
#
# 모델 카드 권장 사항을 적용한 측정:
#   (a) thinking ON/OFF 비교 (단일 사용자 시나리오)
#   (c) max-model-len=131072 — 서버 옵션이라 docker-compose.bench.yaml 사용
# 의도적으로 적용하지 않음:
#   (d) --language-model-only — vision 기능 유지
#
# 사전 조건:
#   - docker-compose.bench.yaml로 vLLM 기동되어 있어야 함 (max-model-len=131072)
#   - 기존 운영 compose는 종료된 상태
#
# 사용법:
#   ./run-bench.sh                  # 모든 시나리오 (instruct + thinking)
#   ./run-bench.sh instruct         # instruct 모드만
#   ./run-bench.sh thinking         # thinking 모드만
#   ./run-bench.sh compare          # 단일 사용자 시나리오 instruct vs thinking 비교만

set -euo pipefail

cd "$(dirname "$0")"

SCENARIO="${1:-all}"
TS=$(date +%Y%m%d-%H%M%S)
RESULT_DIR="./results-${TS}"
mkdir -p "$RESULT_DIR"

# 의존성 확인 (PEP 668 환경 대응 — venv 자동 생성)
PY="python3"
if ! python3 -c "import aiohttp" 2>/dev/null; then
  echo "[setup] aiohttp not found. creating isolated venv..."
  python3 -m venv ./.venv
  ./.venv/bin/pip install --quiet --upgrade pip
  ./.venv/bin/pip install --quiet aiohttp
  PY="./.venv/bin/python3"
fi
echo "[python] $($PY --version)"

echo "================================================="
echo "Qwen3.6-35B-A3B 벤치마크 — vLLM 직접 호출"
echo "scenario: $SCENARIO"
echo "================================================="

# 사전 체크: 4개 포트 모두 200 응답하는지
echo "[health check]"
for p in 8000 8001 8002 8003; do
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 http://localhost:$p/health || echo "000")
  echo "  port $p: $code"
  if [ "$code" != "200" ]; then
    echo "  [error] port $p not healthy. abort."
    echo "  hint: docker compose -f docker-compose.bench.yaml up -d 후 모델 로딩(2-3분) 대기."
    exit 1
  fi
done

# 측정 시작 전 vLLM 옵션 검증 — non-default args에 max_model_len=131072가 보여야 함
echo ""
echo "[verify vllm options] non-default args (gpu0 기준)"
docker compose -f docker-compose.bench.yaml logs vllm-gpu0 2>&1 \
  | grep -i "non-default args" | tail -1 \
  || echo "  (compose 파일 경로 다르면 docker logs <container>로 직접 확인)"

run_instruct () {
  echo ""
  echo ">>> [instruct] short prompt"
  $PY benchmark.py \
    --instances 1,2,4 \
    --concurrency 1,4,16,32,64 \
    --requests-per-test 128 \
    --max-tokens 256 \
    --prompt short \
    --thinking off \
    --output "$RESULT_DIR/instruct-short.json"

  echo ""
  echo ">>> [instruct] long prompt"
  $PY benchmark.py \
    --instances 1,2,4 \
    --concurrency 1,4,16,32 \
    --requests-per-test 64 \
    --max-tokens 256 \
    --prompt long \
    --thinking off \
    --output "$RESULT_DIR/instruct-long.json"
}

run_thinking () {
  # thinking 모드: max-tokens 8192 (reasoning이 수천 토큰 소비)
  # 동시성도 낮춰서 측정 (긴 응답 × 높은 동시성은 시간이 너무 걸림)
  echo ""
  echo ">>> [thinking] short prompt — 단일/저동시성"
  $PY benchmark.py \
    --instances 1,4 \
    --concurrency 1,4,16 \
    --requests-per-test 32 \
    --max-tokens 8192 \
    --prompt short \
    --thinking on \
    --output "$RESULT_DIR/thinking-short.json"

  echo ""
  echo ">>> [thinking] long prompt — 단일 사용자만"
  $PY benchmark.py \
    --instances 1,4 \
    --concurrency 1,4 \
    --requests-per-test 16 \
    --max-tokens 8192 \
    --prompt long \
    --thinking on \
    --output "$RESULT_DIR/thinking-long.json"
}

run_compare () {
  # 같은 매트릭스로 on/off만 다르게 — 비교 가능한 데이터 생성
  echo ""
  echo ">>> [compare] thinking OFF (baseline)"
  $PY benchmark.py \
    --instances 1,4 \
    --concurrency 1,16 \
    --requests-per-test 32 \
    --max-tokens 2048 \
    --prompt short \
    --thinking off \
    --output "$RESULT_DIR/compare-off.json"

  echo ""
  echo ">>> [compare] thinking ON"
  $PY benchmark.py \
    --instances 1,4 \
    --concurrency 1,16 \
    --requests-per-test 32 \
    --max-tokens 2048 \
    --prompt short \
    --thinking on \
    --output "$RESULT_DIR/compare-on.json"
}

case "$SCENARIO" in
  instruct)
    run_instruct
    ;;
  thinking)
    run_thinking
    ;;
  compare)
    run_compare
    ;;
  all)
    run_instruct
    run_thinking
    run_compare
    ;;
  *)
    echo "unknown scenario: $SCENARIO"
    echo "usage: $0 [all|instruct|thinking|compare]"
    exit 1
    ;;
esac

# 결과 분석 보고서 생성
echo ""
echo ">>> generating report"
$PY analyze.py "$RESULT_DIR" > "$RESULT_DIR/report.md"
echo ""
echo "[done] results saved to: $RESULT_DIR/"
echo "[report] $RESULT_DIR/report.md"
