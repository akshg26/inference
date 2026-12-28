"""Profile warmed MAX matmul runners and record raw samples and summaries."""

import argparse
import csv
import random
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from src.runtime.execute import prepare_runner
from benchmarks.matmul_probe import check_result, make_fixture, positive_int
from src.runtime.partition import partition_rows


def measure_clock_overhead(samples: int = 1000) -> float:
    durations = []
    for _ in range(samples):
        start = perf_counter_ns()
        durations.append(perf_counter_ns() - start)
    return float(np.mean(durations))


def sweep(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    raw, summaries = [], []
    order = random.Random(args.seed)
    clock_ns = measure_clock_overhead()

    for m in args.rows:
        start = perf_counter_ns()
        x, w = make_fixture(m, args.k, args.n, seed=args.seed)
        fixture_ms = (perf_counter_ns() - start) / 1e6
        configurations = {}
        for fraction in (0.0, 1.0, *args.splits):
            cpu, gpu = partition_rows(m, fraction)
            if not cpu:
                configurations["gpu", 0] = 0.0
            elif not gpu:
                configurations["cpu", m] = 1.0
            else:
                configurations.setdefault(("sequential", len(cpu)), fraction)
                configurations.setdefault(("concurrent", len(cpu)), fraction)

        cases = list(configurations)
        order.shuffle(cases)
        prepared = {}
        for mode, cpu_rows in cases:
            fraction = configurations[mode, cpu_rows]
            gpu_rows = m - cpu_rows
            flops = 2 * m * args.k * args.n
            # Logical operand/output bytes per active device. Excludes caches,
            # allocator effects, host assembly, and additional transfer traffic.
            bytes_est = x.itemsize * (
                m * (args.k + args.n)
                + (1 + int(bool(cpu_rows and gpu_rows))) * args.k * args.n
            )
            gpu_copy_bytes = (
                x.itemsize * (gpu_rows * (args.k + args.n) + args.k * args.n)
                if gpu_rows else 0
            )
            summary = dict(
                m=m, k=args.k, n=args.n, dtype=str(x.dtype), seed=args.seed,
                mode=mode, cpu_fraction=fraction, cpu_rows=cpu_rows,
                gpu_rows=gpu_rows, fixture_ms=fixture_ms, timer_overhead_ns=clock_ns,
                warmup_runs=args.warmup, requested_samples=args.repeat,
                flops_est=flops, logical_bytes_est=bytes_est,
                gpu_copy_payload_bytes_est=gpu_copy_bytes,
                flops_per_logical_byte_est=flops / bytes_est,
                setup_ms="", p50_ms="", p95_ms="", rows_per_second_at_p50="",
                speedup_vs_gpu="", status="ok", error="",
            )
            summaries.append(summary)
            try:
                start = perf_counter_ns()
                run = prepare_runner(x, w, fraction, concurrent=mode == "concurrent")
                summary["setup_ms"] = (perf_counter_ns() - start) / 1e6
                for _ in range(args.warmup):
                    result = run()
                check_result(x, w, result)
            except RuntimeError as error:
                summary.update(status="runtime_error", error=str(error))
                continue
            prepared[mode, cpu_rows] = run, summary, []

        for sample in range(1, args.repeat + 1):
            cases = list(prepared)
            order.shuffle(cases)
            for index, case in enumerate(cases, start=1):
                run, summary, timings = prepared[case]
                start = perf_counter_ns()
                result = run()
                elapsed = (perf_counter_ns() - start) / 1e6
                timings.append(elapsed)
                raw.append(dict(
                    m=m, k=args.k, n=args.n, dtype=str(x.dtype), seed=args.seed,
                    mode=case[0], cpu_rows=case[1], sample=sample,
                    order_in_round=index, latency_ms=elapsed,
                ))

        for _, summary, timings in prepared.values():
            p50, p95 = np.percentile(timings, [50, 95])
            summary.update(p50_ms=p50, p95_ms=p95, rows_per_second_at_p50=m * 1000 / p50)
        if ("gpu", 0) in prepared:
            baseline = prepared["gpu", 0][1]["p50_ms"]
            for _, summary, _ in prepared.values():
                summary["speedup_vs_gpu"] = baseline / summary["p50_ms"]

    return raw, summaries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=positive_int, default=[1, 8, 32, 128, 256, 512])
    parser.add_argument("--k", type=positive_int, default=512)
    parser.add_argument("--n", type=positive_int, default=512)
    parser.add_argument("--splits", nargs="*", type=float, default=[0.1, 0.25, 0.5, 0.75])
    parser.add_argument("--warmup", type=positive_int, default=2)
    parser.add_argument("--repeat", type=positive_int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/raw/matmul"))
    args = parser.parse_args()
    if any(not 0 <= fraction <= 1 for fraction in args.splits):
        parser.error("--splits must be between 0 and 1")
    args.output.mkdir(parents=True, exist_ok=True)
    raw, summaries = sweep(args)
    for name, rows in (("samples.csv", raw), ("summary.csv", summaries)):
        if rows:
            with (args.output / name).open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print(f"Wrote {len(raw)} samples and {len(summaries)} configurations to {args.output}")
    return int(any(row["status"] != "ok" for row in summaries))


if __name__ == "__main__":
    raise SystemExit(main())
