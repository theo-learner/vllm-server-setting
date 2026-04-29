# 10-thinking 벤치마크 (재작성판)

기존 벤치마크의 thinking 측정 누락 문제를 해결한 버전.

## 기존 벤치마크의 문제점

기존 `10-thinking-c8` 결과는 TTFT 257ms / TPOT 16.7ms로 chat 워크로드와 거의 동일했음.
이는 다음 중 하나가 발생했다는 신호:

1. `enable_thinking=false`로 호출되어 thinking이 발동 안 함
2. `max_tokens`가 작아서 thinking이 잘림 (`finish_reason: length`)
3. 벤치마크 스크립트가 reasoning 토큰을 측정하지 않음 (TTFT만 봄)

reasoning 모델의 본질적 비용은 **thinking phase 자체**인데 그 시간이 측정에서 빠진 것.

## 이 스크립트가 측정하는 것

| 메트릭 | 의미 |
|---|---|
| **TTFT** | 첫 토큰까지 (기존과 동일) |
| **TTFA** | 최종 답변의 첫 토큰까지 (사용자가 진짜 답을 보기까지) |
| **thinking_duration** | reasoning 단계 소요 시간 |
| **E2E** | 응답 완료까지 전체 시간 |
| **reasoning_tokens** | thinking 단계에서 생성된 토큰 |
| **answer_tokens** | 최종 답변 토큰 |
| **tok/s** | 출력 속도 (전체 토큰 / 출력 시간) |

## 사용법

### 1. 진단 모드 (먼저 실행 권장, 1분 미만)

thinking이 실제로 켜졌는지 thinking on/off 1회씩 비교:

```bash
cd ~/bench-thinking
./run_bench.sh --diagnostic
```

출력 예시 (정상):
```
--- enable_thinking=False ---
  TTFT: 87ms
  E2E: 4200ms
  reasoning_tokens: 0
  answer_tokens: 312

--- enable_thinking=True ---
  TTFT: 92ms
  E2E: 28400ms              <- 5배 이상 차이
  reasoning_tokens: 1847    <- 100+ 이상이면 OK
  answer_tokens: 285
```

reasoning_tokens가 0이거나 E2E 차이가 적으면 vLLM 설정 문제 (reasoning-parser 미적용).
이 경우 02_TROUBLESHOOTING.md 증상 10 참조.

### 2. 기본 벤치마크

진단 + 본 벤치마크 (c=1,2,4,8 × prompts 8개 × 2 repeats = 약 64회 요청):

```bash
./run_bench.sh
```

소요 시간: 모델 응답 속도에 따라 10~30분.

### 3. A/B 비교 (thinking on vs off)

같은 prompt로 thinking 켰을 때와 껐을 때 비교 (총 128회 요청):

```bash
./run_bench.sh --ab
```

이게 가장 의미 있는 측정. thinking이 latency에 얼마나 비용을 추가하는지 정량화.

### 4. 특정 동시성만

```bash
./run_bench.sh --concurrency 1,8
```

### 5. 다른 GPU instance 측정 (편차 분석)

```bash
./run_bench.sh --port 8000  # gpu0
./run_bench.sh --port 8001  # gpu1
./run_bench.sh --port 8002  # gpu2
./run_bench.sh --port 8003  # gpu3
```

GPU 편차 8.7% 원인 분석에 활용.

## 출력 해석

### Sanity check 결과

벤치마크 끝에 표시되는 진단:

```
[OK]   thinking-c1     thinking 발동률 14/16 (88%), truncated 0건
[WARN] thinking-c8     thinking 발동률 9/16 (56%), truncated 3건
```

- **OK**: 80% 이상 reasoning_tokens >= 50 (정상 thinking 동작)
- **WARN**: 50~80% (일부 prompt에서 thinking 발동 안 함)
- **FAIL**: 50% 미만 (parser 문제 의심)
- **truncated**: max_tokens에 걸려 thinking이 잘림 → max_tokens 증액 필요

### 권장 SLO 설정 (벤치마크 후)

P95 TTFA를 SLO 기준으로 잡으면 사용자가 실제 답을 보기까지의 시간을 보장 가능.
LiteLLM의 timeout 값도 P99 E2E보다 30% 여유 있게 설정.

## 주요 prompt 셋

다단계 reasoning이 필요한 8개 문제로 구성:
- 다단계 산수 (2개)
- 논리 퍼즐 (1개)
- 코드 디버깅 (1개)
- 수학 증명 (1개)
- 시스템 설계 reasoning (1개)
- 조합 추론 (1개)
- 알고리즘 설계 (1개)

너무 단순한 문제는 thinking을 발동 안 하므로 의도적으로 추론 비용이 큰 것만 선별.

## 결과 파일

`results/thinking-<timestamp>.json` 형식으로 저장:
- `summaries`: 시나리오별 통계 (mean/p50/p95/p99/min/max)
- `raw_results`: 모든 개별 요청의 원시 측정값 (재분석용)

## 의존성

- Python 3.10+
- aiohttp (자동 설치됨)

PEP 668 환경(Ubuntu 24.04)에서는 `~/bench-venv`에 격리 설치.
