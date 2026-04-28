#!/usr/bin/env python3
"""벤치마크 결과 JSON을 마크다운 리포트로 변환"""
import json
import sys
from pathlib import Path
from collections import defaultdict


def load_all(result_dir: Path):
    all_results = []
    for f in sorted(result_dir.glob("*.json")):
        with f.open() as fh:
            data = json.load(fh)
        for r in data:
            r["_source"] = f.stem
            all_results.append(r)
    return all_results


def fmt_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |"]
    out.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def main():
    if len(sys.argv) < 2:
        print("usage: analyze.py <result_dir>", file=sys.stderr)
        sys.exit(1)

    result_dir = Path(sys.argv[1])
    results = load_all(result_dir)

    print(f"# Qwen3.6-35B-A3B 벤치마크 결과")
    print(f"\n결과 디렉토리: `{result_dir}`")
    print(f"총 측정 지점: {len(results)}\n")

    # thinking ON 결과가 있는지 확인
    has_thinking_on = any(r.get("thinking_mode") == "on" for r in results)

    # 섹션별 분리: source × prompt × thinking_mode
    grouped = defaultdict(list)
    for r in results:
        key = (r.get("_source", ""), r.get("prompt_type", ""), r.get("thinking_mode", "off"))
        grouped[key].append(r)

    for (source, prompt, thinking), items in sorted(grouped.items()):
        title = f"{source} / prompt={prompt} / thinking={thinking}"
        print(f"\n## {title}\n")

        # 정렬: instance_count, concurrency
        items.sort(key=lambda x: (x["instance_count"], x["concurrency"]))

        if thinking == "on":
            # thinking 모드: 사용자 체감 latency(TTFC), content throughput 강조
            rows = []
            for r in items:
                ok_ratio = f"{r['successful']}/{r['total_requests']}"
                tpot = f"{r['tpot_p50_ms']:.1f}" if r["tpot_p50_ms"] > 0 else "n/a"
                reasoning_pct = f"{r.get('reasoning_ratio', 0)*100:.0f}%"
                rows.append([
                    r["instance_count"],
                    r["concurrency"],
                    ok_ratio,
                    f"{r['ttft_p50_ms']:.0f}",
                    f"{r.get('ttfc_p50_ms', 0):.0f}",
                    f"{r.get('ttfc_p95_ms', 0):.0f}",
                    tpot,
                    f"{r['throughput_tok_s']:.1f}",
                    f"{r.get('content_throughput_tok_s', 0):.1f}",
                    reasoning_pct,
                    f"{r['throughput_req_s']:.2f}",
                    f"{r['duration_s']:.1f}",
                ])
            print(fmt_table(
                ["인스턴스", "동시성", "성공/총",
                 "TTFT p50 (ms)", "TTFC p50 (ms)", "TTFC p95 (ms)",
                 "TPOT p50 (ms)", "전체 tok/s", "content tok/s",
                 "reasoning 비율", "req/s", "duration (s)"],
                rows,
            ))
            print("\n> **TTFC** = Time To First Content. 사용자가 첫 visible token을 보는 시점.\n"
                  "> thinking 모드에서는 TTFT(첫 reasoning 토큰)와 TTFC(첫 content 토큰) 차이가 큼.")
        else:
            # instruct 모드: 기존 형식
            rows = []
            for r in items:
                ok_ratio = f"{r['successful']}/{r['total_requests']}"
                tpot = f"{r['tpot_p50_ms']:.1f}" if r["tpot_p50_ms"] > 0 else "n/a"
                per_stream = f"{1000/r['tpot_p50_ms']:.1f}" if r["tpot_p50_ms"] > 0 else "n/a"
                rows.append([
                    r["instance_count"],
                    r["concurrency"],
                    ok_ratio,
                    f"{r['ttft_p50_ms']:.0f}",
                    f"{r['ttft_p95_ms']:.0f}",
                    tpot,
                    per_stream,
                    f"{r['throughput_tok_s']:.1f}",
                    f"{r['throughput_req_s']:.2f}",
                    f"{r['duration_s']:.1f}",
                ])
            print(fmt_table(
                ["인스턴스", "동시성", "성공/총", "TTFT p50 (ms)", "TTFT p95 (ms)",
                 "TPOT p50 (ms)", "스트림당 tok/s", "총 tok/s", "req/s", "duration (s)"],
                rows,
            ))

        # 라우팅 분포 (인스턴스 ≥ 2일 때만)
        multi = [r for r in items if r["instance_count"] >= 2 and r.get("endpoint_distribution")]
        if multi:
            print(f"\n### 라우팅 분포 (round-robin 검증)\n")
            for r in multi:
                dist = r["endpoint_distribution"]
                if not dist:
                    continue
                total = sum(dist.values())
                parts = ", ".join(
                    f"{ep.split(':')[2].split('/')[0]}={cnt} ({100*cnt/total:.0f}%)"
                    for ep, cnt in sorted(dist.items())
                )
                print(f"- inst={r['instance_count']}, conc={r['concurrency']}: {parts}")

    # ===== 요약 인사이트 =====
    print("\n## 핵심 인사이트\n")

    # 인스턴스 개수별 최대 throughput (short prompt, thinking off 기준)
    short_off = [r for r in results
                 if r.get("prompt_type") == "short" and r.get("thinking_mode", "off") == "off"]
    by_inst = defaultdict(list)
    for r in short_off:
        by_inst[r["instance_count"]].append(r["throughput_tok_s"])

    if by_inst:
        print("### 인스턴스 개수별 최대 throughput (short prompt, thinking OFF)\n")
        rows = []
        baseline = max(by_inst.get(1, [0])) if by_inst.get(1) else 0
        for inst in sorted(by_inst.keys()):
            peak = max(by_inst[inst])
            scale = f"{peak/baseline:.2f}x" if baseline > 0 else "n/a"
            rows.append([inst, f"{peak:.1f}", scale])
        print(fmt_table(["인스턴스 수", "최대 throughput (tok/s)", "1인스턴스 대비"], rows))

    # 단일 사용자 latency 비교 (thinking on vs off)
    if has_thinking_on:
        single_user = [r for r in results
                       if r["concurrency"] == 1 and r.get("prompt_type") == "short"]
        single_user.sort(key=lambda x: (x["instance_count"], x.get("thinking_mode", "off")))
        if single_user:
            print("\n### 단일 사용자 latency (concurrency=1, short prompt) — thinking ON vs OFF\n")
            rows = []
            for r in single_user:
                tm = r.get("thinking_mode", "off")
                ttfc = r.get("ttfc_p50_ms", r["ttft_p50_ms"])
                content_tps = r.get("content_throughput_tok_s", r["throughput_tok_s"])
                rows.append([
                    r["instance_count"],
                    tm,
                    f"{r['ttft_p50_ms']:.0f}",
                    f"{ttfc:.0f}",
                    f"{r['tpot_p50_ms']:.1f}" if r["tpot_p50_ms"] > 0 else "n/a",
                    f"{content_tps:.1f}",
                    f"{r.get('reasoning_ratio', 0)*100:.0f}%",
                ])
            print(fmt_table(
                ["인스턴스 수", "thinking", "TTFT p50 (ms)", "TTFC p50 (ms)",
                 "TPOT p50 (ms)", "content tok/s", "reasoning 비율"],
                rows,
            ))
            print("\n> **TTFC**가 thinking 모드의 사용자 체감 응답 시작 시간.")
            print("> **content tok/s**가 사용자에게 보이는 throughput.")
    else:
        # thinking off만 있을 때 기존 표
        single_user = [r for r in short_off if r["concurrency"] == 1]
        single_user.sort(key=lambda x: x["instance_count"])
        if single_user:
            print("\n### 단일 사용자 latency (concurrency=1, short prompt)\n")
            rows = []
            for r in single_user:
                rows.append([
                    r["instance_count"],
                    f"{r['ttft_p50_ms']:.0f}",
                    f"{r['tpot_p50_ms']:.1f}",
                    f"{1000/r['tpot_p50_ms']:.1f}" if r["tpot_p50_ms"] > 0 else "n/a",
                ])
            print(fmt_table(
                ["인스턴스 수", "TTFT p50 (ms)", "TPOT p50 (ms)", "스트림당 tok/s"],
                rows,
            ))

    # Thinking 모드 영향 (있을 때만)
    if has_thinking_on:
        # 같은 (inst, conc, prompt) 조합에서 on/off 차이
        print("\n### Thinking 모드 영향 (같은 매트릭스 비교)\n")
        bucket = defaultdict(dict)
        for r in results:
            key = (r["instance_count"], r["concurrency"], r["prompt_type"])
            tm = r.get("thinking_mode", "off")
            bucket[key][tm] = r

        rows = []
        for key, modes in sorted(bucket.items()):
            if "on" not in modes or "off" not in modes:
                continue
            inst, conc, prompt = key
            r_on = modes["on"]
            r_off = modes["off"]
            rows.append([
                inst, conc, prompt,
                f"{r_off['throughput_tok_s']:.1f}",
                f"{r_on.get('content_throughput_tok_s', 0):.1f}",
                f"{r_off['ttft_p50_ms']:.0f}",
                f"{r_on.get('ttfc_p50_ms', 0):.0f}",
                f"{r_on.get('reasoning_ratio', 0)*100:.0f}%",
            ])
        if rows:
            print(fmt_table(
                ["inst", "conc", "prompt",
                 "OFF tok/s", "ON content tok/s",
                 "OFF TTFT", "ON TTFC", "reasoning 비율"],
                rows,
            ))
            print("\n> **유효 throughput 비교**: thinking OFF의 throughput vs thinking ON의 content throughput.\n"
                  "> thinking은 reasoning에 토큰을 소비하므로 content throughput이 떨어지는 게 정상.\n"
                  "> 단, 정확도가 더 높아지므로 워크로드별 trade-off 판단 필요.")
        else:
            print("(같은 매트릭스에서 ON/OFF 짝이 없어 비교 불가)")


if __name__ == "__main__":
    main()
