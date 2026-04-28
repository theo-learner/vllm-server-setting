#!/bin/bash
# run_all.sh - 전체 시나리오 일괄 실행
# 약 30-40분 소요 (게이트웨이 제외 기준)
# tmux 안에서 실행 권장: tmux new -s bench
#
# 게이트웨이 측정은 기본 제외. 활성화하려면:
#   SKIP_GATEWAY=0 LITELLM_API_KEY=sk-... bash scripts/run_all.sh

set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# 모든 시나리오가 같은 RUN_TS를 공유하도록 미리 export
export RUN_TS="$(date +%Y%m%d-%H%M%S)"

source "${SCRIPT_DIR}/00_env.sh"

log "########################################"
log "# Tokamak vLLM Benchmark Suite"
log "# Model: ${MODEL_REPO}"
log "# RUN_TS: ${RUN_TS}"
log "########################################"

START=$(date +%s)

# 1. 워밍업
bash "${SCRIPT_DIR}/01_warmup.sh"

# 2. 핵심 4 시나리오
bash "${SCRIPT_DIR}/02_chat.sh"
bash "${SCRIPT_DIR}/03_agent.sh"
bash "${SCRIPT_DIR}/04_coding.sh"
bash "${SCRIPT_DIR}/05_longctx.sh"

# 3. endpoint 편차 검증
bash "${SCRIPT_DIR}/07_per_endpoint.sh"

# 4. goodput SLO
bash "${SCRIPT_DIR}/08_goodput.sh"

# 5. 게이트웨이 (옵트인: SKIP_GATEWAY=0 으로 명시 활성화)
if [ "${SKIP_GATEWAY:-1}" = "0" ]; then
    if [ -n "${LITELLM_API_KEY:-}" ]; then
        bash "${SCRIPT_DIR}/06_gateway.sh"
    else
        log "SKIP: 06_gateway.sh (SKIP_GATEWAY=0 이지만 LITELLM_API_KEY 미설정)"
    fi
else
    log "SKIP: 06_gateway.sh (게이트웨이 측정 비활성화 — 활성화하려면 SKIP_GATEWAY=0)"
fi

END=$(date +%s)
DUR=$((END - START))
log "########################################"
log "# All scenarios completed in $((DUR / 60))m $((DUR % 60))s"
log "# Results: ${RESULTS_DIR}"
log "########################################"

# 자동 요약
log ""
log "=== Summary ==="
python3 "${SCRIPT_DIR}/compare.py" "${RESULTS_DIR}" || \
    log "WARN: compare.py 실행 실패 (수동 실행: python3 ${SCRIPT_DIR}/compare.py ${RESULTS_DIR})"
