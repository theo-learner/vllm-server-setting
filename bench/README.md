# Qwen3.6-35B-A3B 벤치마크 도구

Tokamak GPU 서버의 vLLM 성능 baseline 측정용 스크립트 모음.
새 모델 배포 시 동일한 스크립트로 비교 측정하여 회귀를 검증한다.

## 디렉토리 구조

```
bench/
├── README.md                       # 본 문서
├── scripts/
│   ├── 00_env.sh                   # 공통 환경변수
│   ├── 01_warmup.sh                # 워밍업 (페이지 캐시 + JIT)
│   ├── 02_chat.sh                  # 채팅 워크로드 (TTFT 중심)
│   ├── 03_agent.sh                 # 에이전트 워크로드 (균형)
│   ├── 04_coding.sh                # 코딩 워크로드 (Tok/s 중심)
│   ├── 05_longctx.sh               # Long context 워크로드
│   ├── 06_gateway.sh               # LiteLLM 게이트웨이 경유 측정
│   ├── 07_per_endpoint.sh          # 4개 endpoint 각각 단독 측정
│   ├── 08_goodput.sh               # SLO goodput 측정
│   ├── run_all.sh                  # 전체 시나리오 일괄 실행
│   └── compare.py                  # 결과 비교/요약 스크립트
├── configs/
│   └── scenarios.yaml              # 시나리오 정의 (참고용)
└── results/
    └── <timestamp>/                # 실행별 결과 (자동 생성)
```

## 사전 조건

- vLLM 컨테이너가 실행 중 (`docker compose ps`로 4개 모두 healthy)
- 4개 포트(8000-8003) 모두 `/health` 200 응답
- `python3` + `jq` 호스트에 설치 (`sudo apt install -y jq`)

## 빠른 시작

```bash
cd ~/qwen36-vllm/bench

# 1. 워밍업 (1회, 첫 실행 시)
bash scripts/01_warmup.sh

# 2. 전체 baseline 측정 (약 30-40분)
bash scripts/run_all.sh

# 3. 결과 요약 보기
python3 scripts/compare.py results/<timestamp>/
```

## 개별 시나리오 실행

```bash
bash scripts/02_chat.sh        # 채팅 (TTFT 중심)
bash scripts/03_agent.sh       # 에이전트 (균형)
bash scripts/04_coding.sh      # 코딩 (Tok/s 중심)
bash scripts/05_longctx.sh     # Long context
bash scripts/06_gateway.sh     # 게이트웨이 경유
bash scripts/07_per_endpoint.sh  # 4 endpoint 각각
bash scripts/08_goodput.sh     # SLO 검증
```

## 새 모델 배포 시 회귀 비교

새 모델을 배포한 후 동일한 스크립트를 새 디렉토리에서 실행:

```bash
mkdir -p ~/<new-model>-vllm/bench
cp -r ~/qwen36-vllm/bench/scripts ~/<new-model>-vllm/bench/

# 새 모델 정보로 환경변수만 수정
vi ~/<new-model>-vllm/bench/scripts/00_env.sh

# 실행 후 비교
python3 scripts/compare.py \
  ~/qwen36-vllm/bench/results/<old-ts>/ \
  ~/<new-model>-vllm/bench/results/<new-ts>/
```

## 결과 해석

각 시나리오 JSON에 다음 필드가 들어있다:

| 필드 | 의미 | 워크로드별 중요도 |
|---|---|---|
| `mean_ttft_ms` / `p99_ttft_ms` | Time to First Token | 챗봇 ★★★★★ |
| `output_throughput` | tok/s (출력 기준) | 코딩 ★★★★★ |
| `mean_tpot_ms` | Time per Output Token | 모든 워크로드 |
| `mean_itl_ms` | Inter-Token Latency | 스트리밍 UX |
| `request_throughput` | req/s | 동시성 평가 |

## 주의사항

- 측정 중 다른 트래픽(LiteLLM 게이트웨이 외부 요청 등)이 들어오면 결과 왜곡됨.
  운영 시간 외(새벽) 또는 트래픽 차단 후 실행 권장.
- 첫 시나리오는 항상 워밍업 효과로 살짝 느림. `01_warmup.sh` 먼저 실행.
- 결과는 `results/<timestamp>/` 에 자동 분리 저장. 비교 시 디렉토리 단위로.
