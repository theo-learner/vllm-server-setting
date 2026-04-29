#!/usr/bin/env python3
"""
10-thinking 벤치마크 (재작성판)

기존 벤치마크의 문제: TTFT/TPOT만 측정해서 thinking 모델의 실제 비용 누락.
이 스크립트는 reasoning 모델의 본질적 비용을 측정한다:

1. TTFT (time to first token) - 첫 토큰까지
2. TTFA (time to final answer) - thinking 종료 후 첫 답변 토큰까지
3. E2E latency - 응답 완료까지 전체 시간
4. reasoning_tokens / answer_tokens 분리
5. thinking on/off A/B 비교

사용법:
  python3 bench_thinking.py --base-url http://localhost:8000 \
      --model Qwen/Qwen3.6-35B-A3B \
      --concurrency 1,2,4,8 \
      --output results/thinking-$(date +%Y%m%d-%H%M%S).json
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional

import aiohttp


# ----------------------------------------------------------------------------
# 프롬프트 셋
# ----------------------------------------------------------------------------
# thinking이 실제로 발동되도록 reasoning 비용이 큰 문제들로 구성.
# 너무 단순한 산수는 thinking을 잘 안 쓰므로 의도적으로 다단계 추론이 필요한 문제.
# ----------------------------------------------------------------------------

THINKING_PROMPTS = [
    # 다단계 산수 (thinking 안 쓰면 거의 항상 틀림)
    "What is 2847 × 3619? Then divide that by 17. Show your full reasoning step by step.",
    "If a train leaves Seoul at 9:13 AM going 87 km/h and another leaves Busan at 10:47 AM "
    "going 124 km/h on the same 380km track, at what time and distance from Seoul do they meet? "
    "Show all calculations.",

    # 논리 퍼즐 (thinking 발동 거의 보장)
    "Five houses in a row, each a different color. The Norwegian lives in the first house. "
    "The person in the red house drinks coffee. The green house is immediately to the right of "
    "the white house. The Brit lives in the red house. The Swede has a dog. Who has fish? "
    "Reason through systematically.",

    # 코드 디버깅 reasoning
    "This Python code has a subtle bug:\n"
    "```python\n"
    "def merge_sorted(a, b):\n"
    "    result = []\n"
    "    i = j = 0\n"
    "    while i < len(a) and j < len(b):\n"
    "        if a[i] < b[j]:\n"
    "            result.append(a[i])\n"
    "            i += 1\n"
    "        else:\n"
    "            result.append(b[j])\n"
    "            j += 1\n"
    "    result.extend(a[i:])\n"
    "    return result\n"
    "```\n"
    "Find the bug and explain why it happens. Trace through with a=[1,3,5], b=[2,4,6,8].",

    # 수학 증명 (긴 reasoning)
    "Prove that the square root of 2 is irrational. Use proof by contradiction. "
    "Walk through every step of the logic.",

    # 다단계 분석
    "A company has 3 servers handling 10000 requests per minute total. Server A is twice as "
    "fast as Server B, and Server C is 1.5 times as fast as Server B. If we add a 4th server "
    "identical to A, what's the new throughput and how should load be distributed? "
    "Show all your reasoning.",

    # 조합 추론
    "How many ways can you arrange the letters of MISSISSIPPI such that no two I's are adjacent? "
    "Walk through your counting strategy step by step.",

    # 알고리즘 설계
    "Design an algorithm to find the kth smallest element in a binary search tree. "
    "Explain the time/space complexity and why it works. Walk through with an example tree.",
]


# ----------------------------------------------------------------------------
# 측정 데이터 구조
# ----------------------------------------------------------------------------

@dataclass
class RequestMetrics:
    """단일 요청의 모든 측정값"""
    prompt_idx: int
    enable_thinking: bool
    success: bool

    # 시간 측정 (모두 초 단위)
    t_start: float = 0.0          # 요청 전송 시각
    t_first_token: float = 0.0    # 첫 토큰 도착
    t_thinking_end: float = 0.0   # </think> 또는 reasoning 필드 종료 시각
    t_final_answer: float = 0.0   # 최종 답변의 첫 토큰
    t_end: float = 0.0            # 응답 완료

    # 토큰 카운트
    reasoning_tokens: int = 0
    answer_tokens: int = 0
    total_tokens: int = 0

    # finish_reason, 에러 등
    finish_reason: str = ""
    error: str = ""

    # 응답 일부 (디버깅용, 처음 200자만)
    reasoning_preview: str = ""
    content_preview: str = ""

    @property
    def ttft_ms(self) -> float:
        """Time to first token"""
        if self.t_first_token == 0:
            return 0
        return (self.t_first_token - self.t_start) * 1000

    @property
    def ttfa_ms(self) -> float:
        """Time to final answer (사용자가 진짜 답을 보기까지)"""
        if self.t_final_answer == 0:
            return 0
        return (self.t_final_answer - self.t_start) * 1000

    @property
    def thinking_duration_ms(self) -> float:
        """Thinking phase 소요 시간"""
        if self.t_thinking_end == 0 or self.t_first_token == 0:
            return 0
        return (self.t_thinking_end - self.t_first_token) * 1000

    @property
    def e2e_ms(self) -> float:
        """End-to-end 전체 latency"""
        if self.t_end == 0:
            return 0
        return (self.t_end - self.t_start) * 1000

    @property
    def output_tok_per_sec(self) -> float:
        """출력 속도 (전체 토큰 / 출력 시간)"""
        if self.t_end == 0 or self.t_first_token == 0:
            return 0
        duration = self.t_end - self.t_first_token
        if duration <= 0:
            return 0
        return self.total_tokens / duration


# ----------------------------------------------------------------------------
# 단일 요청 실행
# ----------------------------------------------------------------------------

async def run_one_request(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompt: str,
    prompt_idx: int,
    enable_thinking: bool,
    max_tokens: int,
    timeout: int,
) -> RequestMetrics:
    """단일 요청을 streaming으로 보내고 토큰별 시간 기록.

    streaming 응답을 파싱해서:
    - 첫 토큰 도착 시각 (TTFT)
    - reasoning 단계 종료 시각 (thinking_end)
    - 최종 답변 첫 토큰 시각 (TTFA)
    - 마지막 토큰 시각 (E2E)
    """
    m = RequestMetrics(
        prompt_idx=prompt_idx,
        enable_thinking=enable_thinking,
        success=False,
    )

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }

    reasoning_chunks = []
    content_chunks = []
    in_reasoning_phase = False
    reasoning_done = False

    m.t_start = time.perf_counter()

    try:
        async with session.post(
            f"{base_url}/v1/chat/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                m.error = f"HTTP {resp.status}: {body[:300]}"
                return m

            async for raw_line in resp.content:
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                # usage 정보 (마지막 청크에 들어옴)
                if "usage" in chunk and chunk["usage"]:
                    usage = chunk["usage"]
                    # vLLM의 usage 필드 구조 (모델/버전마다 다를 수 있음)
                    m.total_tokens = usage.get("completion_tokens", 0)
                    completion_details = usage.get("completion_tokens_details", {}) or {}
                    m.reasoning_tokens = completion_details.get("reasoning_tokens", 0)
                    if m.reasoning_tokens > 0:
                        m.answer_tokens = m.total_tokens - m.reasoning_tokens
                    else:
                        m.answer_tokens = m.total_tokens

                if "choices" not in chunk or not chunk["choices"]:
                    continue

                choice = chunk["choices"][0]
                delta = choice.get("delta", {}) or {}
                finish = choice.get("finish_reason")

                # 첫 토큰 도착
                now = time.perf_counter()
                if m.t_first_token == 0 and (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")):
                    m.t_first_token = now

                # vLLM의 reasoning parser가 분리한 경우
                # delta.reasoning_content 또는 delta.reasoning 필드로 들어옴
                reasoning_delta = delta.get("reasoning_content") or delta.get("reasoning")
                content_delta = delta.get("content")

                if reasoning_delta:
                    if not in_reasoning_phase:
                        in_reasoning_phase = True
                    reasoning_chunks.append(reasoning_delta)

                if content_delta:
                    # reasoning 단계가 끝나고 첫 content가 도착한 시점
                    if in_reasoning_phase and not reasoning_done:
                        m.t_thinking_end = now
                        m.t_final_answer = now
                        reasoning_done = True
                    elif m.t_final_answer == 0:
                        # reasoning이 분리되지 않았거나 thinking off인 경우
                        m.t_final_answer = m.t_first_token
                    content_chunks.append(content_delta)

                if finish:
                    m.finish_reason = finish

            m.t_end = time.perf_counter()
            m.success = True

    except asyncio.TimeoutError:
        m.error = f"timeout after {timeout}s"
    except Exception as e:
        m.error = f"{type(e).__name__}: {str(e)[:200]}"

    # reasoning이 분리 안 된 경우 fallback: content에서 <think>...</think> 파싱
    full_reasoning = "".join(reasoning_chunks)
    full_content = "".join(content_chunks)

    if not full_reasoning and "<think>" in full_content and "</think>" in full_content:
        start = full_content.find("<think>") + len("<think>")
        end = full_content.find("</think>")
        if start < end:
            full_reasoning = full_content[start:end]
            full_content = full_content[:full_content.find("<think>")] + full_content[end + len("</think>"):]
            # 이 경우 시간 측정은 부정확 (streaming 중 분리 못 했으므로)

    m.reasoning_preview = full_reasoning[:200].replace("\n", " ")
    m.content_preview = full_content[:200].replace("\n", " ")

    # reasoning_tokens가 usage에 없으면 char 길이로 근사
    if m.reasoning_tokens == 0 and full_reasoning:
        # 대략 4 chars = 1 token (영문 기준)
        m.reasoning_tokens = max(1, len(full_reasoning) // 4)
        if m.total_tokens > 0:
            m.answer_tokens = max(0, m.total_tokens - m.reasoning_tokens)

    return m


# ----------------------------------------------------------------------------
# 시나리오 실행 (concurrency 레벨별)
# ----------------------------------------------------------------------------

async def run_scenario(
    base_url: str,
    model: str,
    concurrency: int,
    enable_thinking: bool,
    repeats: int,
    max_tokens: int,
    timeout: int,
) -> list[RequestMetrics]:
    """주어진 동시성 레벨로 prompts × repeats 만큼 요청 발사"""
    label = f"thinking={enable_thinking} c={concurrency}"
    print(f"\n[{label}] starting...", flush=True)

    # 작업 목록: 각 prompt를 repeats번 반복
    tasks_def = []
    for r in range(repeats):
        for i, prompt in enumerate(THINKING_PROMPTS):
            tasks_def.append((i, prompt))

    results: list[RequestMetrics] = []
    semaphore = asyncio.Semaphore(concurrency)

    connector = aiohttp.TCPConnector(limit=concurrency * 2)
    async with aiohttp.ClientSession(connector=connector) as session:
        async def bounded(idx, prompt):
            async with semaphore:
                return await run_one_request(
                    session=session,
                    base_url=base_url,
                    model=model,
                    prompt=prompt,
                    prompt_idx=idx,
                    enable_thinking=enable_thinking,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )

        coros = [bounded(idx, p) for idx, p in tasks_def]

        completed = 0
        total = len(coros)
        for fut in asyncio.as_completed(coros):
            m = await fut
            results.append(m)
            completed += 1
            status = "OK" if m.success else f"FAIL({m.error[:40]})"
            print(
                f"  [{label}] {completed}/{total} "
                f"ttft={m.ttft_ms:6.0f}ms "
                f"e2e={m.e2e_ms:7.0f}ms "
                f"reasoning_tok={m.reasoning_tokens:5d} "
                f"answer_tok={m.answer_tokens:4d} "
                f"finish={m.finish_reason} {status}",
                flush=True,
            )

    return results


# ----------------------------------------------------------------------------
# 통계 / 요약
# ----------------------------------------------------------------------------

def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def summarize(results: list[RequestMetrics], label: str) -> dict:
    ok = [r for r in results if r.success]
    fail = [r for r in results if not r.success]
    truncated = [r for r in ok if r.finish_reason == "length"]

    if not ok:
        return {
            "label": label,
            "total": len(results),
            "success": 0,
            "failures": len(fail),
            "errors": [r.error for r in fail][:5],
        }

    ttft = [r.ttft_ms for r in ok]
    ttfa = [r.ttfa_ms for r in ok if r.ttfa_ms > 0]
    e2e = [r.e2e_ms for r in ok]
    thinking_dur = [r.thinking_duration_ms for r in ok if r.thinking_duration_ms > 0]
    reasoning_toks = [r.reasoning_tokens for r in ok]
    answer_toks = [r.answer_tokens for r in ok]
    total_toks = [r.total_tokens for r in ok]
    tok_per_sec = [r.output_tok_per_sec for r in ok if r.output_tok_per_sec > 0]

    def stat_block(values: list[float]) -> dict:
        if not values:
            return {"mean": 0, "p50": 0, "p95": 0, "p99": 0, "min": 0, "max": 0}
        return {
            "mean": round(statistics.mean(values), 1),
            "p50": round(percentile(values, 50), 1),
            "p95": round(percentile(values, 95), 1),
            "p99": round(percentile(values, 99), 1),
            "min": round(min(values), 1),
            "max": round(max(values), 1),
        }

    return {
        "label": label,
        "total": len(results),
        "success": len(ok),
        "failures": len(fail),
        "truncated": len(truncated),
        "ttft_ms": stat_block(ttft),
        "ttfa_ms": stat_block(ttfa),
        "thinking_duration_ms": stat_block(thinking_dur),
        "e2e_ms": stat_block(e2e),
        "reasoning_tokens": stat_block([float(x) for x in reasoning_toks]),
        "answer_tokens": stat_block([float(x) for x in answer_toks]),
        "total_tokens": stat_block([float(x) for x in total_toks]),
        "output_tok_per_sec": stat_block(tok_per_sec),
        "thinking_actually_engaged": sum(1 for t in reasoning_toks if t >= 50),
    }


def print_summary_table(summaries: list[dict]):
    """A/B 비교 테이블 출력"""
    print("\n" + "=" * 120)
    print("  Thinking Benchmark Summary")
    print("=" * 120)
    print(
        f"{'scenario':<25} {'reqs':>5} {'ok':>4} {'trunc':>5} "
        f"{'TTFT(ms)':>10} {'TTFA(ms)':>10} {'E2E(ms)':>10} "
        f"{'think_dur':>10} {'r_toks':>8} {'a_toks':>8} {'tok/s':>8}"
    )
    print("-" * 120)
    for s in summaries:
        print(
            f"{s['label']:<25} "
            f"{s['total']:>5} {s['success']:>4} {s.get('truncated', 0):>5} "
            f"{s['ttft_ms']['mean']:>10.0f} "
            f"{s['ttfa_ms']['mean']:>10.0f} "
            f"{s['e2e_ms']['mean']:>10.0f} "
            f"{s['thinking_duration_ms']['mean']:>10.0f} "
            f"{s['reasoning_tokens']['mean']:>8.0f} "
            f"{s['answer_tokens']['mean']:>8.0f} "
            f"{s['output_tok_per_sec']['mean']:>8.1f}"
        )

    print("\n" + "=" * 120)
    print("  Sanity checks")
    print("=" * 120)
    for s in summaries:
        engaged = s.get("thinking_actually_engaged", 0)
        ratio = engaged / s["success"] * 100 if s["success"] > 0 else 0
        flag = "OK" if ratio >= 80 else "WARN" if ratio >= 50 else "FAIL"
        print(
            f"  [{flag}] {s['label']:<25} "
            f"thinking 발동률 {engaged}/{s['success']} ({ratio:.0f}%), "
            f"truncated {s.get('truncated', 0)}건"
        )


# ----------------------------------------------------------------------------
# 진단 모드 (단일 요청으로 thinking이 실제 켜졌는지 검증)
# ----------------------------------------------------------------------------

async def diagnostic_check(base_url: str, model: str):
    """thinking on/off 비교로 측정 신뢰성 검증"""
    print("\n" + "=" * 80)
    print("  진단: thinking on vs off 비교 (각 1회씩)")
    print("=" * 80)

    test_prompt = THINKING_PROMPTS[0]  # 다단계 산수
    async with aiohttp.ClientSession() as session:
        for thinking in [False, True]:
            print(f"\n--- enable_thinking={thinking} ---")
            m = await run_one_request(
                session=session,
                base_url=base_url,
                model=model,
                prompt=test_prompt,
                prompt_idx=0,
                enable_thinking=thinking,
                max_tokens=8192,
                timeout=300,
            )
            print(f"  success: {m.success}")
            print(f"  finish_reason: {m.finish_reason}")
            print(f"  TTFT: {m.ttft_ms:.0f}ms")
            print(f"  TTFA: {m.ttfa_ms:.0f}ms")
            print(f"  E2E: {m.e2e_ms:.0f}ms")
            print(f"  reasoning_tokens: {m.reasoning_tokens}")
            print(f"  answer_tokens: {m.answer_tokens}")
            print(f"  reasoning preview: {m.reasoning_preview[:150]}...")
            print(f"  content preview:   {m.content_preview[:150]}...")
            if m.error:
                print(f"  ERROR: {m.error}")

    print("\n[해석]")
    print("  thinking=True에서 reasoning_tokens가 100+ 이상 나오면 정상.")
    print("  reasoning_tokens=0이면 parser 미적용 또는 enable_thinking 무시됨.")
    print("  E2E 시간이 thinking on/off 사이에 5배+ 차이 나야 thinking이 실제 동작 중.")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

async def main():
    parser = argparse.ArgumentParser(description="10-thinking 벤치마크 (재작성판)")
    parser.add_argument("--base-url", default="http://localhost:8000",
                        help="vLLM endpoint base URL (default: http://localhost:8000)")
    parser.add_argument("--model", required=True,
                        help="모델명 (예: Qwen/Qwen3.6-35B-A3B)")
    parser.add_argument("--concurrency", default="1,2,4,8",
                        help="동시성 레벨 (콤마 구분, default: 1,2,4,8)")
    parser.add_argument("--repeats", type=int, default=2,
                        help="각 동시성에서 prompt 셋을 몇 번 반복할지 (default: 2)")
    parser.add_argument("--max-tokens", type=int, default=8192,
                        help="응답 최대 토큰 (default: 8192, thinking 보존 위해 충분히 크게)")
    parser.add_argument("--timeout", type=int, default=300,
                        help="요청당 timeout 초 (default: 300)")
    parser.add_argument("--output", default=None,
                        help="결과 JSON 저장 경로 (default: results/thinking-<timestamp>.json)")
    parser.add_argument("--ab-compare", action="store_true",
                        help="thinking on/off A/B 비교 모드 (off도 같이 측정)")
    parser.add_argument("--diagnostic", action="store_true",
                        help="진단 모드만 실행하고 종료")
    args = parser.parse_args()

    # 진단 모드: 본 벤치마크 전에 thinking 동작 확인
    if args.diagnostic:
        await diagnostic_check(args.base_url, args.model)
        return

    # 진단 항상 먼저 실행 (1분 미만)
    await diagnostic_check(args.base_url, args.model)

    # 본 벤치마크
    concurrency_levels = [int(c) for c in args.concurrency.split(",")]
    summaries = []
    all_results = {}

    print("\n" + "=" * 80)
    print(f"  본 벤치마크 시작 (prompts={len(THINKING_PROMPTS)}, repeats={args.repeats})")
    print("=" * 80)

    scenarios = [(c, True) for c in concurrency_levels]
    if args.ab_compare:
        scenarios += [(c, False) for c in concurrency_levels]

    for concurrency, enable_thinking in scenarios:
        suffix = "" if enable_thinking else "-NOTHINK"
        label = f"thinking-c{concurrency}{suffix}"

        results = await run_scenario(
            base_url=args.base_url,
            model=args.model,
            concurrency=concurrency,
            enable_thinking=enable_thinking,
            repeats=args.repeats,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
        )

        summary = summarize(results, label)
        summaries.append(summary)
        all_results[label] = [asdict(r) for r in results]

    print_summary_table(summaries)

    # 결과 저장
    output_path = args.output
    if output_path is None:
        os.makedirs("results", exist_ok=True)
        output_path = f"results/thinking-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({
            "config": {
                "base_url": args.base_url,
                "model": args.model,
                "concurrency": concurrency_levels,
                "repeats": args.repeats,
                "max_tokens": args.max_tokens,
                "ab_compare": args.ab_compare,
                "timestamp": datetime.now().isoformat(),
            },
            "summaries": summaries,
            "raw_results": all_results,
        }, f, indent=2, default=str)

    print(f"\n결과 저장: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
