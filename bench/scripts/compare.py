#!/usr/bin/env python3
"""
compare.py - vLLM benchmark 결과 비교/요약 도구

사용법:
  # 단일 디렉토리 요약
  python3 compare.py results/20260428-120000/

  # 두 디렉토리 비교 (예: 모델 변경 전후)
  python3 compare.py results/20260428-120000/ results/20260428-180000/

표준 라이브러리만 사용 (json, sys, pathlib, statistics).
PEP 668 환경에서 추가 설치 불필요.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


# ----- 결과 로딩 -----

KEY_FIELDS = [
    "duration",
    "completed",
    "total_input_tokens",
    "total_output_tokens",
    "request_throughput",
    "output_throughput",
    "total_token_throughput",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "median_tpot_ms",
    "p99_tpot_ms",
    "mean_itl_ms",
    "median_itl_ms",
    "p99_itl_ms",
    "mean_e2el_ms",
    "median_e2el_ms",
    "p99_e2el_ms",
    "request_goodput",
]


def load_result(p: Path) -> dict[str, Any]:
    try:
        with p.open() as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"  WARN: failed to load {p.name}: {e}", file=sys.stderr)
        return {}


def load_dir(d: Path) -> dict[str, dict[str, Any]]:
    """디렉토리에서 모든 .json 결과 로드. 파일명(확장자 제외)을 키로."""
    results = {}
    for p in sorted(d.glob("*.json")):
        data = load_result(p)
        if data:
            results[p.stem] = data
    return results


# ----- 포맷터 -----

def fmt_ms(v: Any) -> str:
    if v is None or v == "":
        return "  -  "
    try:
        return f"{float(v):7.1f}"
    except (TypeError, ValueError):
        return "  -  "


def fmt_tps(v: Any) -> str:
    if v is None:
        return "  -  "
    try:
        return f"{float(v):7.1f}"
    except (TypeError, ValueError):
        return "  -  "


def fmt_int(v: Any) -> str:
    if v is None:
        return "  -  "
    try:
        return f"{int(v):>5}"
    except (TypeError, ValueError):
        return "  -  "


def pct_change(new: Any, old: Any) -> str:
    """변화율을 부호와 함께 반환. 양수=증가, 음수=감소."""
    try:
        n = float(new)
        o = float(old)
        if o == 0:
            return "  N/A"
        change = (n - o) / o * 100
        sign = "+" if change >= 0 else ""
        return f"{sign}{change:5.1f}%"
    except (TypeError, ValueError):
        return "  N/A"


# ----- 출력 -----

def print_header(title: str):
    print()
    print("=" * 100)
    print(f"  {title}")
    print("=" * 100)


def print_summary_table(results: dict[str, dict[str, Any]]):
    """단일 디렉토리 요약 테이블."""
    if not results:
        print("(결과 없음)")
        return

    # 헤더
    print(
        f"{'scenario':<30} "
        f"{'reqs':>6} "
        f"{'tok/s':>8} "
        f"{'TTFT(ms)':>10} "
        f"{'P99 TTFT':>10} "
        f"{'TPOT(ms)':>10} "
        f"{'ITL(ms)':>10} "
        f"{'goodput':>8}"
    )
    print("-" * 100)

    for name in sorted(results):
        r = results[name]
        goodput = r.get("request_goodput")
        goodput_str = fmt_tps(goodput) if goodput is not None else "    -   "

        print(
            f"{name:<30} "
            f"{fmt_int(r.get('completed'))} "
            f"{fmt_tps(r.get('output_throughput'))} "
            f"{fmt_ms(r.get('mean_ttft_ms'))} "
            f"{fmt_ms(r.get('p99_ttft_ms'))} "
            f"{fmt_ms(r.get('mean_tpot_ms'))} "
            f"{fmt_ms(r.get('mean_itl_ms'))} "
            f"{goodput_str}"
        )


def print_diff_table(
    name_a: str,
    results_a: dict[str, dict[str, Any]],
    name_b: str,
    results_b: dict[str, dict[str, Any]],
):
    """두 디렉토리 비교."""
    common = sorted(set(results_a) & set(results_b))
    if not common:
        print("(공통 시나리오 없음)")
        return

    print(f"비교: {name_a}  →  {name_b}")
    print()
    print(
        f"{'scenario':<30} "
        f"{'tok/s (A→B)':>22} "
        f"{'TTFT (A→B)':>22} "
        f"{'TPOT (A→B)':>22}"
    )
    print("-" * 100)

    for n in common:
        a = results_a[n]
        b = results_b[n]

        tok_a = a.get("output_throughput")
        tok_b = b.get("output_throughput")
        ttft_a = a.get("mean_ttft_ms")
        ttft_b = b.get("mean_ttft_ms")
        tpot_a = a.get("mean_tpot_ms")
        tpot_b = b.get("mean_tpot_ms")

        tok_str = f"{fmt_tps(tok_a)}→{fmt_tps(tok_b)} {pct_change(tok_b, tok_a)}"
        ttft_str = f"{fmt_ms(ttft_a)}→{fmt_ms(ttft_b)} {pct_change(ttft_b, ttft_a)}"
        tpot_str = f"{fmt_ms(tpot_a)}→{fmt_ms(tpot_b)} {pct_change(tpot_b, tpot_a)}"

        print(
            f"{n:<30} "
            f"{tok_str:>22} "
            f"{ttft_str:>22} "
            f"{tpot_str:>22}"
        )

    print()
    print("주: tok/s는 +가 개선, TTFT/TPOT는 -가 개선")


def print_workload_insights(results: dict[str, dict[str, Any]]):
    """워크로드별 핵심 지표 추출."""
    print()
    print_header("Workload Insights")

    # 채팅 (TTFT 중심)
    chat_results = {k: v for k, v in results.items() if k.startswith("02-chat-")}
    if chat_results:
        print()
        print("[Chat workload — TTFT 중심]")
        for k in sorted(chat_results):
            r = chat_results[k]
            mean_ttft = r.get("mean_ttft_ms")
            p99_ttft = r.get("p99_ttft_ms")
            tok = r.get("output_throughput")
            verdict = ""
            if mean_ttft is not None:
                if mean_ttft < 500:
                    verdict = "GOOD (체감 즉시)"
                elif mean_ttft < 1000:
                    verdict = "OK (체감 빠름)"
                elif mean_ttft < 2000:
                    verdict = "MARGINAL (체감 살짝 느림)"
                else:
                    verdict = "POOR (체감 느림)"
            print(f"  {k:<25} mean TTFT={fmt_ms(mean_ttft)}ms "
                  f"P99={fmt_ms(p99_ttft)}ms tok/s={fmt_tps(tok)}  {verdict}")

    # 코딩 (Tok/s 중심)
    coding_results = {k: v for k, v in results.items() if k.startswith("04-coding-")}
    if coding_results:
        print()
        print("[Coding workload — Tok/s 중심]")
        for k in sorted(coding_results):
            r = coding_results[k]
            tok = r.get("output_throughput")
            mean_ttft = r.get("mean_ttft_ms")
            verdict = ""
            if tok is not None:
                if tok > 200:
                    verdict = "GOOD (코드 생성 빠름)"
                elif tok > 100:
                    verdict = "OK"
                elif tok > 50:
                    verdict = "MARGINAL"
                else:
                    verdict = "POOR (체감 느림)"
            print(f"  {k:<25} tok/s={fmt_tps(tok)} "
                  f"TTFT={fmt_ms(mean_ttft)}ms  {verdict}")

    # endpoint 편차
    ep_results = {k: v for k, v in results.items() if k.startswith("07-gpu")}
    if ep_results:
        print()
        print("[Per-endpoint variance — GPU 간 편차]")
        toks = []
        for k in sorted(ep_results):
            r = ep_results[k]
            tok = r.get("output_throughput")
            ttft = r.get("mean_ttft_ms")
            print(f"  {k:<25} tok/s={fmt_tps(tok)} TTFT={fmt_ms(ttft)}ms")
            if tok is not None:
                try:
                    toks.append(float(tok))
                except (TypeError, ValueError):
                    pass
        if len(toks) >= 2:
            mean = sum(toks) / len(toks)
            spread = (max(toks) - min(toks)) / mean * 100 if mean else 0
            verdict = "정상" if spread < 5 else ("주의" if spread < 15 else "GPU 점검 필요")
            print(f"  --> 편차: {spread:.1f}%  ({verdict})")

    # 게이트웨이 vs 직접
    chat_direct = {k.replace("02-chat-", ""): v for k, v in results.items()
                   if k.startswith("02-chat-")}
    chat_gw = {k.replace("06-gateway-", ""): v for k, v in results.items()
               if k.startswith("06-gateway-")}
    common_c = sorted(set(chat_direct) & set(chat_gw))
    if common_c:
        print()
        print("[Gateway overhead — 게이트웨이 경유 추가 비용]")
        for c in common_c:
            d = chat_direct[c]
            g = chat_gw[c]
            d_ttft = d.get("mean_ttft_ms")
            g_ttft = g.get("mean_ttft_ms")
            d_tok = d.get("output_throughput")
            g_tok = g.get("output_throughput")
            print(
                f"  {c:<10} "
                f"direct: TTFT={fmt_ms(d_ttft)}ms tok/s={fmt_tps(d_tok)}   "
                f"gw: TTFT={fmt_ms(g_ttft)}ms tok/s={fmt_tps(g_tok)}   "
                f"Δ TTFT={pct_change(g_ttft, d_ttft)}"
            )

    # goodput saturation point
    gp_results = {k: v for k, v in results.items() if k.startswith("08-goodput-")}
    if gp_results:
        print()
        print("[Goodput SLO — saturation point]")
        for k in sorted(gp_results):
            r = gp_results[k]
            gp = r.get("request_goodput")
            req_rate = r.get("request_throughput")
            print(f"  {k:<35} req/s={fmt_tps(req_rate)} goodput={fmt_tps(gp)}")


# ----- 메인 -----

def main():
    args = sys.argv[1:]

    if not args or any(a in ("-h", "--help") for a in args):
        print(__doc__)
        sys.exit(0)

    if len(args) == 1:
        d = Path(args[0])
        if not d.is_dir():
            print(f"ERROR: {d} 는 디렉토리가 아님", file=sys.stderr)
            sys.exit(1)
        results = load_dir(d)
        print_header(f"Benchmark Summary: {d}")
        print_summary_table(results)
        print_workload_insights(results)

    elif len(args) == 2:
        d_a, d_b = Path(args[0]), Path(args[1])
        for d in (d_a, d_b):
            if not d.is_dir():
                print(f"ERROR: {d} 는 디렉토리가 아님", file=sys.stderr)
                sys.exit(1)
        ra = load_dir(d_a)
        rb = load_dir(d_b)

        print_header(f"A: {d_a}")
        print_summary_table(ra)

        print_header(f"B: {d_b}")
        print_summary_table(rb)

        print_header("Diff (A → B)")
        print_diff_table(d_a.name, ra, d_b.name, rb)

    else:
        print("ERROR: 인자 개수가 올바르지 않음 (1 또는 2)", file=sys.stderr)
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
