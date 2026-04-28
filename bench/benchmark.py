#!/usr/bin/env python3
"""
Qwen3.6-35B-A3B 성능 벤치마크
- 인스턴스 개수(1/2/4) × 동시성(1/4/16/32/64) 매트릭스 측정
- TTFT, TPOT, throughput(tok/s), E2E latency 수집
- vLLM 인스턴스 직접 호출 (포트 8000-8003)
- thinking ON/OFF 토글 가능
- thinking ON 시 reasoning 토큰과 content 토큰 throughput을 분리 측정

사용법:
  # Instruct 모드 (thinking OFF, default)
  python3 benchmark.py --instances 1,2,4 --concurrency 1,4,16,32,64

  # Thinking 모드 (모델 카드 default 모드)
  python3 benchmark.py --thinking on --instances 4 --concurrency 1,16,64 \
                       --max-tokens 8192 --output thinking-on.json
"""

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List

import aiohttp


# ----------- 프롬프트 데이터 -----------

SHORT_PROMPT = (
    "Explain the difference between tensor parallelism and pipeline parallelism "
    "in distributed LLM inference. Keep your answer concise."
)

# 약 2000 토큰 길이의 long context 프롬프트 (반복으로 채움)
LONG_PROMPT_BASE = """You are analyzing a Solidity smart contract for a Layer 2 rollup system.
The contract implements optimistic rollup challenge mechanisms with fraud proofs.
Below is a fragment of the dispute game state machine. Review it for security issues.

```solidity
contract DisputeGame {
    enum GameStatus { IN_PROGRESS, CHALLENGER_WINS, DEFENDER_WINS }
    struct ClaimData {
        uint32 parentIndex;
        bool countered;
        Claim claim;
        uint128 position;
        uint128 clock;
    }
    mapping(uint256 => ClaimData) public claims;
    uint256 public claimDataLen;

    function attack(uint256 _parentIndex, Claim _claim) external payable {
        ClaimData storage parent = claims[_parentIndex];
        require(!parent.countered, "already countered");
        uint128 newPosition = parent.position * 2;
        claims[claimDataLen++] = ClaimData({
            parentIndex: uint32(_parentIndex),
            countered: false,
            claim: _claim,
            position: newPosition,
            clock: uint128(block.timestamp)
        });
        parent.countered = true;
    }
}
```

Please provide a detailed analysis covering: reentrancy risks, integer overflow,
access control, economic security, and potential MEV vectors.
"""


def build_long_prompt(target_chars: int = 8000) -> str:
    """약 2000토큰 (~8000 chars) 분량의 프롬프트 생성"""
    out = LONG_PROMPT_BASE
    while len(out) < target_chars:
        out += "\n\n" + LONG_PROMPT_BASE
    return out[:target_chars]


# ----------- 모델 카드 권장 sampling parameters -----------
# https://huggingface.co/Qwen/Qwen3.6-35B-A3B 의 Best Practices 섹션 기반.

SAMPLING_PARAMS = {
    "thinking": {
        # Thinking mode for general tasks
        "temperature": 1.0,
        "top_p": 0.95,
        "presence_penalty": 1.5,
        "extra": {"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0},
    },
    "instruct": {
        # Instruct (non-thinking) mode for general tasks
        "temperature": 0.7,
        "top_p": 0.8,
        "presence_penalty": 1.5,
        "extra": {"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0},
    },
}


# ----------- 데이터 클래스 -----------

@dataclass
class RequestResult:
    success: bool
    ttft_ms: float = 0.0          # Time To First Token (any token: reasoning or content)
    ttfc_ms: float = 0.0           # Time To First Content token (thinking 종료 후 첫 visible token)
    tpot_ms: float = 0.0           # Time Per Output Token (avg, after first)
    e2e_ms: float = 0.0            # End-to-end latency
    output_tokens: int = 0          # 총 출력 토큰 (reasoning + content)
    reasoning_tokens: int = 0       # thinking 모드의 reasoning 토큰 수
    content_tokens: int = 0         # 사용자에게 보이는 content 토큰 수
    input_tokens: int = 0
    error: str = ""
    endpoint: str = ""


@dataclass
class BenchResult:
    label: str
    instance_count: int
    concurrency: int
    prompt_type: str
    thinking_mode: str             # "on" or "off"
    total_requests: int
    successful: int
    failed: int
    duration_s: float
    # TTFT / TTFC 통계
    ttft_p50_ms: float = 0.0
    ttft_p95_ms: float = 0.0
    ttft_p99_ms: float = 0.0
    ttft_avg_ms: float = 0.0
    ttfc_p50_ms: float = 0.0       # thinking ON일 때만 의미 있음 (= TTFT + reasoning 시간)
    ttfc_p95_ms: float = 0.0
    # TPOT 통계
    tpot_p50_ms: float = 0.0
    tpot_avg_ms: float = 0.0
    # E2E
    e2e_p50_ms: float = 0.0
    e2e_p95_ms: float = 0.0
    # Throughput (전체 토큰)
    total_output_tokens: int = 0
    throughput_tok_s: float = 0.0
    throughput_req_s: float = 0.0
    # Throughput (content 토큰만 — 사용자 체감 throughput)
    total_content_tokens: int = 0
    total_reasoning_tokens: int = 0
    content_throughput_tok_s: float = 0.0
    reasoning_ratio: float = 0.0   # reasoning_tokens / total_output_tokens
    # 인스턴스별 분포
    endpoint_distribution: dict = field(default_factory=dict)


# ----------- 단일 요청 -----------

async def stream_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    thinking_mode: str,
) -> RequestResult:
    """vLLM에 streaming chat completions 요청을 보내고 TTFT/TPOT 측정.

    thinking_mode:
      - "off": chat_template_kwargs.enable_thinking=False (Instruct 모드)
      - "on":  thinking 활성화 (모델 카드 default)
    """
    headers = {"Content-Type": "application/json"}

    sp = SAMPLING_PARAMS["thinking" if thinking_mode == "on" else "instruct"]

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": sp["temperature"],
        "top_p": sp["top_p"],
        "presence_penalty": sp["presence_penalty"],
    }

    # chat_template_kwargs를 최상위에 배치 (curl 직접 호출과 호환)
    chat_template_kwargs = {}
    if thinking_mode == "off":
        chat_template_kwargs["enable_thinking"] = False
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = chat_template_kwargs

    # vLLM이 받는 추가 sampling 옵션 — extra 키들
    for k, v in sp["extra"].items():
        payload[k] = v

    result = RequestResult(success=False, endpoint=url)
    start = time.perf_counter()
    first_any_token_time = None     # reasoning 또는 content 첫 토큰
    first_content_token_time = None  # content (visible) 첫 토큰
    last_token_time = None
    reasoning_tokens_local = 0
    content_tokens_local = 0
    output_tokens = 0
    input_tokens = 0

    try:
        async with session.post(
            url, headers=headers, json=payload, timeout=aiohttp.ClientTimeout(total=600)
        ) as resp:
            if resp.status != 200:
                err_text = await resp.text()
                result.error = f"HTTP {resp.status}: {err_text[:200]}"
                return result

            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                # usage 정보는 마지막 청크에 들어옴 (stream_options.include_usage)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                    output_tokens = usage.get("completion_tokens", output_tokens)
                    input_tokens = usage.get("prompt_tokens", input_tokens)

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                content = delta.get("content")
                reasoning = delta.get("reasoning") or delta.get("reasoning_content")

                if reasoning:
                    now = time.perf_counter()
                    if first_any_token_time is None:
                        first_any_token_time = now
                    last_token_time = now
                    reasoning_tokens_local += 1  # 청크 단위 카운트 (정확한 토큰은 usage에서)

                if content:
                    now = time.perf_counter()
                    if first_any_token_time is None:
                        first_any_token_time = now
                    if first_content_token_time is None:
                        first_content_token_time = now
                    last_token_time = now
                    content_tokens_local += 1

        end = time.perf_counter()

        if first_any_token_time is None:
            result.error = "no tokens received"
            return result

        if output_tokens == 0:
            output_tokens = 1  # 안전장치

        result.success = True
        result.ttft_ms = (first_any_token_time - start) * 1000
        result.e2e_ms = (end - start) * 1000
        result.output_tokens = output_tokens
        result.input_tokens = input_tokens

        # TTFC: 사용자에게 보이는 첫 토큰까지 — thinking 모드에서 사용자 체감 latency
        if first_content_token_time:
            result.ttfc_ms = (first_content_token_time - start) * 1000
        else:
            # content가 한 번도 안 나온 경우 (max_tokens 부족 등) — TTFT와 동일 처리
            result.ttfc_ms = result.ttft_ms

        # vLLM의 usage는 reasoning+content 합산만 줌. 청크 카운트로 비율 추정.
        local_total = reasoning_tokens_local + content_tokens_local
        if local_total > 0 and output_tokens > 0:
            ratio_reasoning = reasoning_tokens_local / local_total
            result.reasoning_tokens = int(output_tokens * ratio_reasoning)
            result.content_tokens = output_tokens - result.reasoning_tokens
        else:
            result.reasoning_tokens = 0
            result.content_tokens = output_tokens

        # TPOT: 첫 토큰 이후 시간을 (output_tokens - 1)로 나눔
        if output_tokens > 1 and last_token_time and last_token_time > first_any_token_time:
            result.tpot_ms = ((last_token_time - first_any_token_time) * 1000) / (output_tokens - 1)
        else:
            result.tpot_ms = 0.0

    except asyncio.TimeoutError:
        result.error = "timeout"
    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"

    return result


# ----------- 벤치마크 실행 -----------

async def run_benchmark_round(
    endpoints: List[str],
    model: str,
    prompt: str,
    prompt_type: str,
    concurrency: int,
    total_requests: int,
    max_tokens: int,
    thinking_mode: str,
) -> BenchResult:
    """concurrency만큼 동시 요청을 유지하면서 total_requests만큼 처리"""
    label = f"{len(endpoints)}inst_c{concurrency}_{prompt_type}_think{thinking_mode}"
    print(f"\n[{label}] endpoints={len(endpoints)} concurrency={concurrency} "
          f"requests={total_requests} thinking={thinking_mode}")

    sem = asyncio.Semaphore(concurrency)

    connector = aiohttp.TCPConnector(limit=concurrency * 2, force_close=False)
    async with aiohttp.ClientSession(connector=connector) as session:

        async def one_request(idx: int):
            async with sem:
                # 라운드 로빈으로 endpoints에 분배
                url = endpoints[idx % len(endpoints)]
                return await stream_request(session, url, model, prompt, max_tokens, thinking_mode)

        bench_start = time.perf_counter()
        tasks = [one_request(i) for i in range(total_requests)]
        results = await asyncio.gather(*tasks)
        bench_end = time.perf_counter()

    duration = bench_end - bench_start
    successful = [r for r in results if r.success]
    failed = [r for r in results if not r.success]

    if failed:
        print(f"  [warn] {len(failed)}/{len(results)} failed. sample: {failed[0].error}")

    if not successful:
        return BenchResult(
            label=label,
            instance_count=len(endpoints),
            concurrency=concurrency,
            prompt_type=prompt_type,
            thinking_mode=thinking_mode,
            total_requests=total_requests,
            successful=0,
            failed=len(failed),
            duration_s=duration,
        )

    ttfts = sorted(r.ttft_ms for r in successful)
    ttfcs = sorted(r.ttfc_ms for r in successful)
    tpots = sorted(r.tpot_ms for r in successful if r.tpot_ms > 0)
    e2es = sorted(r.e2e_ms for r in successful)
    total_out = sum(r.output_tokens for r in successful)
    total_content = sum(r.content_tokens for r in successful)
    total_reasoning = sum(r.reasoning_tokens for r in successful)

    def pct(arr, p):
        if not arr:
            return 0.0
        k = max(0, min(len(arr) - 1, int(round((p / 100) * (len(arr) - 1)))))
        return arr[k]

    # 인스턴스별 분포 (라운드 로빈 검증)
    dist = {}
    for r in successful:
        dist[r.endpoint] = dist.get(r.endpoint, 0) + 1

    bench = BenchResult(
        label=label,
        instance_count=len(endpoints),
        concurrency=concurrency,
        prompt_type=prompt_type,
        thinking_mode=thinking_mode,
        total_requests=total_requests,
        successful=len(successful),
        failed=len(failed),
        duration_s=duration,
        ttft_p50_ms=pct(ttfts, 50),
        ttft_p95_ms=pct(ttfts, 95),
        ttft_p99_ms=pct(ttfts, 99),
        ttft_avg_ms=statistics.mean(ttfts) if ttfts else 0,
        ttfc_p50_ms=pct(ttfcs, 50),
        ttfc_p95_ms=pct(ttfcs, 95),
        tpot_p50_ms=pct(tpots, 50),
        tpot_avg_ms=statistics.mean(tpots) if tpots else 0,
        e2e_p50_ms=pct(e2es, 50),
        e2e_p95_ms=pct(e2es, 95),
        total_output_tokens=total_out,
        throughput_tok_s=total_out / duration if duration > 0 else 0,
        throughput_req_s=len(successful) / duration if duration > 0 else 0,
        total_content_tokens=total_content,
        total_reasoning_tokens=total_reasoning,
        content_throughput_tok_s=total_content / duration if duration > 0 else 0,
        reasoning_ratio=(total_reasoning / total_out) if total_out > 0 else 0,
        endpoint_distribution=dist,
    )

    print(f"  TTFT  p50={bench.ttft_p50_ms:.0f}ms  p95={bench.ttft_p95_ms:.0f}ms")
    if thinking_mode == "on":
        print(f"  TTFC  p50={bench.ttfc_p50_ms:.0f}ms  p95={bench.ttfc_p95_ms:.0f}ms  "
              f"(사용자 체감 first-content)")
    if bench.tpot_p50_ms > 0:
        print(f"  TPOT  p50={bench.tpot_p50_ms:.1f}ms  ({1000/bench.tpot_p50_ms:.1f} tok/s per stream)")
    else:
        print(f"  TPOT  n/a")
    print(f"  Throughput (all):     {bench.throughput_tok_s:.1f} tok/s total, {bench.throughput_req_s:.2f} req/s")
    if thinking_mode == "on":
        print(f"  Throughput (content): {bench.content_throughput_tok_s:.1f} tok/s "
              f"(reasoning ratio: {bench.reasoning_ratio*100:.0f}%)")
    print(f"  Tokens: {total_out} total ({total_content} content + {total_reasoning} reasoning) over {duration:.1f}s")

    return bench


# ----------- 워밍업 -----------

async def warmup(endpoints: List[str], model: str, thinking_mode: str) -> None:
    """각 endpoint에 워밍업 요청 1번씩 (KV 캐시/CUDA graph 안정화)"""
    print(f"\n[warmup] sending 1 short request to each endpoint (thinking={thinking_mode})...")
    async with aiohttp.ClientSession() as session:
        tasks = [
            stream_request(session, ep, model, "Hi", max_tokens=16, thinking_mode=thinking_mode)
            for ep in endpoints
        ]
        results = await asyncio.gather(*tasks)
        for ep, r in zip(endpoints, results):
            status = "ok" if r.success else f"FAIL ({r.error})"
            print(f"  {ep}: {status}")


# ----------- 메인 -----------

def parse_csv_ints(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost", help="vLLM 호스트 (기본 localhost)")
    parser.add_argument("--instances", default="1,2,4",
                        help="사용할 인스턴스 개수 리스트 (1=8000만, 2=8000+8001, 4=전부)")
    parser.add_argument("--concurrency", default="1,4,16,32,64",
                        help="동시성 레벨 리스트")
    parser.add_argument("--requests-per-test", type=int, default=128,
                        help="각 (instances, concurrency) 조합당 요청 수")
    parser.add_argument("--max-tokens", type=int, default=256,
                        help="응답 토큰 수 상한 (thinking 모드는 8192+ 권장)")
    parser.add_argument("--prompt", choices=["short", "long", "both"], default="short")
    parser.add_argument("--thinking", choices=["on", "off"], default="off",
                        help="thinking 모드 (off=Instruct, on=Reasoning). 모델 카드 default는 ON.")
    parser.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B",
                        help="vLLM에 보낼 model 이름 (HF repo 경로)")
    parser.add_argument("--output", default="results.json",
                        help="결과 JSON 파일 경로")
    parser.add_argument("--warmup", action="store_true", default=True)
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    args = parser.parse_args()

    # endpoints 구성 (포트 8000-8003)
    all_ports = [8000, 8001, 8002, 8003]
    all_endpoints = [f"http://{args.host}:{p}/v1/chat/completions" for p in all_ports]
    instance_counts = parse_csv_ints(args.instances)

    # 인스턴스 개수 검증
    for inst in instance_counts:
        if inst < 1 or inst > 4:
            print(f"[error] instance count must be 1~4, got {inst}")
            return

    # thinking 모드인데 max-tokens가 너무 작으면 경고
    if args.thinking == "on" and args.max_tokens < 2048:
        print(f"[warn] thinking 모드는 reasoning 토큰만으로도 수천개를 소비합니다. "
              f"--max-tokens={args.max_tokens}는 부족할 수 있음. 4096+ 권장.")

    concurrencies = parse_csv_ints(args.concurrency)
    prompt_types = ["short", "long"] if args.prompt == "both" else [args.prompt]

    # 워밍업 (사용할 모든 endpoint)
    max_inst = max(instance_counts)
    if args.warmup:
        await warmup(all_endpoints[:max_inst], args.model, args.thinking)

    all_results: List[BenchResult] = []

    for inst_count in instance_counts:
        endpoints = all_endpoints[:inst_count]

        for prompt_type in prompt_types:
            prompt = SHORT_PROMPT if prompt_type == "short" else build_long_prompt()

            for conc in concurrencies:
                # 동시성보다 요청 수가 작으면 의미 없음
                total_req = max(args.requests_per_test, conc * 2)

                result = await run_benchmark_round(
                    endpoints=endpoints,
                    model=args.model,
                    prompt=prompt,
                    prompt_type=prompt_type,
                    concurrency=conc,
                    total_requests=total_req,
                    max_tokens=args.max_tokens,
                    thinking_mode=args.thinking,
                )
                all_results.append(result)

                # 인스턴스 쿨다운
                await asyncio.sleep(2)

    # 결과 저장
    out_path = Path(args.output)
    with out_path.open("w") as f:
        json.dump([asdict(r) for r in all_results], f, indent=2, ensure_ascii=False)
    print(f"\n[saved] {out_path.resolve()}")

    # 요약 표 출력
    print_summary(all_results)


def print_summary(results: List[BenchResult]) -> None:
    print("\n" + "=" * 130)
    print("SUMMARY")
    print("=" * 130)
    # thinking 모드 여부에 따라 헤더 다름
    has_thinking = any(r.thinking_mode == "on" for r in results)

    if has_thinking:
        header = (f"{'inst':>4} {'conc':>4} {'prompt':>6} {'think':>5} {'ok/total':>9} "
                  f"{'TTFT p50':>9} {'TTFC p50':>9} {'TPOT p50':>9} "
                  f"{'all tok/s':>10} {'cont tok/s':>11} {'reasoning %':>11} {'req/s':>7}")
    else:
        header = (f"{'inst':>4} {'conc':>4} {'prompt':>6} {'ok/total':>9} "
                  f"{'TTFT p50':>9} {'TTFT p95':>9} {'TPOT p50':>9} "
                  f"{'tok/s':>10} {'req/s':>7}")
    print(header)
    print("-" * 130)
    for r in results:
        if has_thinking:
            print(
                f"{r.instance_count:>4} {r.concurrency:>4} {r.prompt_type:>6} {r.thinking_mode:>5} "
                f"{r.successful:>4}/{r.total_requests:<4} "
                f"{r.ttft_p50_ms:>8.0f}ms {r.ttfc_p50_ms:>8.0f}ms {r.tpot_p50_ms:>8.1f}ms "
                f"{r.throughput_tok_s:>9.1f} {r.content_throughput_tok_s:>10.1f} "
                f"{r.reasoning_ratio*100:>10.0f}% {r.throughput_req_s:>7.2f}"
            )
        else:
            print(
                f"{r.instance_count:>4} {r.concurrency:>4} {r.prompt_type:>6} "
                f"{r.successful:>4}/{r.total_requests:<4} "
                f"{r.ttft_p50_ms:>8.0f}ms {r.ttft_p95_ms:>8.0f}ms {r.tpot_p50_ms:>8.1f}ms "
                f"{r.throughput_tok_s:>9.1f} {r.throughput_req_s:>7.2f}"
            )
    print("=" * 130)


if __name__ == "__main__":
    asyncio.run(main())
