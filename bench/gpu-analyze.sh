#!/usr/bin/env python3
"""
gpu-monitor.sh가 만든 CSV를 분석.
GPU별 평균/최대 utilization, throttling 발생 여부, 클럭 안정성 등을 확인.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path


def main():
    if len(sys.argv) < 2:
        print("usage: gpu-analyze.py <trace.csv>")
        sys.exit(1)

    path = Path(sys.argv[1])
    if not path.exists():
        print(f"file not found: {path}")
        sys.exit(1)

    by_gpu = defaultdict(lambda: {
        "util": [], "mem": [], "sm": [], "pwr": [], "temp": [],
        "throttle_seen": set(), "samples": 0,
    })

    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                idx = int(row["gpu_index"])
            except (ValueError, KeyError):
                continue
            d = by_gpu[idx]
            d["samples"] += 1
            try:
                d["util"].append(int(row["utilization_gpu"]))
                d["mem"].append(int(row["memory_used_mib"]))
                d["sm"].append(int(row["sm_clock_mhz"]))
                d["pwr"].append(float(row["power_w"]))
                d["temp"].append(int(row["temp_c"]))
            except (ValueError, KeyError):
                pass
            throttle = (row.get("throttle_reasons") or "").strip()
            if throttle and throttle.lower() not in ("not active", "n/a", "0x0", ""):
                d["throttle_seen"].add(throttle)

    if not by_gpu:
        print("no data")
        sys.exit(1)

    print(f"file: {path}")
    print(f"samples per GPU: {by_gpu[next(iter(by_gpu))]['samples']}")
    print()

    # 헤더
    print(f"{'GPU':>3} {'util_avg':>8} {'util_max':>8} {'util_min':>8} "
          f"{'sm_avg':>7} {'sm_min':>7} {'pwr_avg':>8} {'pwr_max':>8} "
          f"{'temp_max':>8} {'mem_max_GiB':>11}  throttle")
    print("-" * 110)

    for idx in sorted(by_gpu.keys()):
        d = by_gpu[idx]
        if not d["util"]:
            continue
        util_avg = sum(d["util"]) / len(d["util"])
        util_max = max(d["util"])
        util_min = min(d["util"])
        sm_avg = sum(d["sm"]) / len(d["sm"])
        sm_min = min(d["sm"])
        pwr_avg = sum(d["pwr"]) / len(d["pwr"])
        pwr_max = max(d["pwr"])
        temp_max = max(d["temp"])
        mem_max_gib = max(d["mem"]) / 1024
        throttle = ", ".join(sorted(d["throttle_seen"])) if d["throttle_seen"] else "none"

        print(f"{idx:>3} {util_avg:>7.1f}% {util_max:>7d}% {util_min:>7d}% "
              f"{sm_avg:>6.0f} {sm_min:>6d} {pwr_avg:>7.1f}W {pwr_max:>7.1f}W "
              f"{temp_max:>6d}°C {mem_max_gib:>10.1f}  {throttle}")

    print()

    # 시간대별 GPU 평균 utilization 비교 (모든 GPU가 동시에 일했는지)
    print("=== Time-window analysis (was load balanced?) ===")
    # 1초 윈도우로 묶어서 평균 utilization 계산
    windowed = defaultdict(lambda: defaultdict(list))
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ts = float(row["timestamp"])
                idx = int(row["gpu_index"])
                util = int(row["utilization_gpu"])
            except (ValueError, KeyError):
                continue
            window = int(ts)
            windowed[window][idx].append(util)

    if windowed:
        # busy window: 적어도 한 GPU가 50%+
        busy_windows = []
        for w, gpus in windowed.items():
            avg_per_gpu = {idx: sum(v)/len(v) for idx, v in gpus.items()}
            if max(avg_per_gpu.values(), default=0) >= 50:
                busy_windows.append((w, avg_per_gpu))

        if busy_windows:
            print(f"busy windows (any GPU >= 50%): {len(busy_windows)} of {len(windowed)} total")
            # GPU별 busy window에서의 평균 활용률
            gpu_busy_avg = defaultdict(list)
            for w, avg_per_gpu in busy_windows:
                for idx, u in avg_per_gpu.items():
                    gpu_busy_avg[idx].append(u)

            print()
            print("GPU utilization during busy periods (1-sec windows):")
            print(f"{'GPU':>3} {'avg':>6} {'p50':>6} {'p95':>6}  imbalance check")
            for idx in sorted(gpu_busy_avg.keys()):
                arr = sorted(gpu_busy_avg[idx])
                avg = sum(arr) / len(arr)
                p50 = arr[len(arr) // 2]
                p95 = arr[int(len(arr) * 0.95)]
                print(f"{idx:>3} {avg:>5.1f}% {p50:>5.0f}% {p95:>5.0f}%")

            # 인밸런스 점수: GPU간 평균 활용률 표준편차
            avgs = [sum(arr)/len(arr) for arr in gpu_busy_avg.values()]
            if len(avgs) > 1:
                mean = sum(avgs) / len(avgs)
                stdev = (sum((x - mean) ** 2 for x in avgs) / len(avgs)) ** 0.5
                print()
                print(f"cross-GPU stdev during busy: {stdev:.1f}% (낮을수록 균형)")
                if stdev > 15:
                    print("  → 부하 분산이 고르지 않음. 라우팅이나 인스턴스 응답 차이 의심.")
        else:
            print("no busy windows detected (all GPUs <50%). 측정 중이 맞는지 확인.")


if __name__ == "__main__":
    main()
