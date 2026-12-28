"""Check transformer block parity and measure completed MAX inference latency."""

import argparse
import csv
import random
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmarks.matmul_probe import positive_int
from src.runtime.max_graphs import select_device
from src.runtime.partition import cpu_features_for_budget, partition_rows
from src.runtime.transformer import _build_block_graph, make_block_fixture, prepare_block_runner, reference_block


def sweep(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    from max.driver import Buffer, CPU
    from max.engine import InferenceSession
    from max.graph import DeviceRef

    gpu = select_device("gpu")
    host = CPU()
    device = DeviceRef.from_device(gpu)
    session = InferenceSession(devices=[host, gpu])
    tolerance = dict(rtol=1e-4, atol=2e-4)
    fields = ("after_attention", "mlp_output", "output")
    order = random.Random(args.seed)
    samples, summaries = [], []

    for batch, sequence, hidden, expansion in args.shape:
        x, weights = make_block_fixture(batch, sequence, hidden, expansion, seed=args.seed)
        expected = reference_block(x, weights)
        activation = Buffer.from_numpy(x).to(gpu)
        row_count = batch * sequence
        configurations = {}
        for fraction in (0.0, *args.splits):
            cpu, _ = partition_rows(row_count, fraction)
            configurations.setdefault(("row_split" if cpu else "gpu_only", len(cpu)), fraction)
        for budget in args.gpu_weight_budgets:
            count = cpu_features_for_budget(weights.up, weights.down, budget)
            configurations.setdefault(("weight_budget", count), budget)

        prepared = {}
        weight_bytes = weights.up.nbytes + weights.down.nbytes
        for (mode, count), setting in configurations.items():
            budget = setting if mode == "weight_budget" else None
            if budget is None:
                cpu_rows = count
                gpu_rows = row_count - count
                cpu_features = expansion if cpu_rows else 0
                gpu_features = expansion if gpu_rows else 0
                label = f"{x.shape}, expansion={expansion}, CPU rows={cpu_rows}/{row_count}"
            else:
                cpu_features = count
                gpu_features = expansion - count
                cpu_rows = row_count if cpu_features else 0
                gpu_rows = row_count if gpu_features else 0
                label = f"{x.shape}, expansion={expansion}, CPU features={cpu_features}/{expansion}"

            config = dict(
                batch=batch, sequence=sequence, hidden=hidden, expansion=expansion,
                seed=args.seed, cpu_fraction=setting if budget is None else None,
                cpu_rows=cpu_rows, gpu_rows=gpu_rows, mode=mode,
                gpu_weight_budget_bytes=budget,
                cpu_mlp_features=cpu_features, gpu_mlp_features=gpu_features,
                cpu_mlp_weight_bytes=weight_bytes // expansion * cpu_features,
                gpu_mlp_weight_bytes=weight_bytes // expansion * gpu_features,
                mlp_transfer_bytes_est=2 * cpu_rows * hidden * x.itemsize,
            )
            summary = dict(
                config, warmup_runs=args.warmup, requested_samples=args.repeat,
                setup_ms="", p50_ms="", p95_ms="", speedup_vs_gpu="",
                status="ok", error="",
            )
            summaries.append(summary)
            print(f"Preparing {label}", flush=True)
            try:
                graph = _build_block_graph(
                    x.shape, weights, device, cpu_rows if budget is None else 0,
                    cpu_features=cpu_features if budget is not None else 0,
                    return_intermediates=True,
                )
                check_model = session.load(graph)
                for actual, field in zip(check_model.execute(activation), fields, strict=True):
                    np.testing.assert_allclose(
                        actual.to(host).to_numpy(), getattr(expected, field),
                        err_msg=f"{label}, {field}", **tolerance,
                    )

                start = perf_counter_ns()
                if budget is None:
                    run = prepare_block_runner(x, weights, cpu_fraction=setting)
                else:
                    run = prepare_block_runner(x, weights, gpu_weight_budget_bytes=budget)
                summary["setup_ms"] = (perf_counter_ns() - start) / 1e6
                for _ in range(args.warmup):
                    result = run()
                np.testing.assert_allclose(result, expected.output, err_msg=label, **tolerance)
            except (RuntimeError, AssertionError) as error:
                summary.update(status="failed", error=str(error))
                print(f"Failed {label}. {error}", flush=True)
                continue
            prepared[mode, count] = run, config, summary, [], label

        for sample in range(1, args.repeat + 1):
            cases = list(prepared)
            order.shuffle(cases)
            for index, case in enumerate(cases, start=1):
                run, config, _, timings, _ = prepared[case]
                start = perf_counter_ns()
                result = run()
                latency_ms = (perf_counter_ns() - start) / 1e6
                timings.append(latency_ms)
                samples.append(dict(
                    config, sample=sample, order_in_round=index, latency_ms=latency_ms,
                ))

        for _, _, summary, timings, _ in prepared.values():
            p50, p95 = np.percentile(timings, [50, 95])
            summary.update(p50_ms=p50, p95_ms=p95)
        baseline = prepared.get(("gpu_only", 0))
        for _, _, summary, _, label in prepared.values():
            p50, p95 = summary["p50_ms"], summary["p95_ms"]
            speedup = "unavailable"
            if baseline is not None:
                summary["speedup_vs_gpu"] = baseline[2]["p50_ms"] / p50
                speedup = f'{summary["speedup_vs_gpu"]:.2f}x'
            print(
                f'{label} | '
                f'p50 {p50:.3f} ms | p95 {p95:.3f} ms | {speedup} vs GPU-only',
                flush=True,
            )

    return samples, summaries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    shapes = parser.add_mutually_exclusive_group()
    shapes.add_argument(
        "--shape", action="append", nargs=4, type=positive_int,
        metavar=("BATCH", "SEQUENCE", "HIDDEN", "EXPANSION"),
        help="Repeat for each shape. Defaults to (1, 128, 256, 1024) and (16, 1, 256, 1024).",
    )
    shapes.add_argument(
        "--router-pilot", choices=("calibration", "heldout"),
        help="Collect one partition of the router pilot with default weight budgets.",
    )
    parser.add_argument("--splits", nargs="*", type=float, default=[0.25, 0.5])
    parser.add_argument(
        "--gpu-weight-budgets", nargs="+", type=int,
        help="GPU MLP weight budgets in bytes. Zero sends the entire MLP to the CPU.",
    )
    parser.add_argument("--warmup", type=positive_int, default=5)
    parser.add_argument("--repeat", type=positive_int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.router_pilot:
        # Reserve entire shapes that were absent from the original block sweep.
        heldout = {(1, 32), (4, 1), (4, 128), (16, 512)}
        args.shape = [
            (batch, sequence, 256, 1024)
            for batch in (1, 4, 16)
            for sequence in (1, 32, 128, 512)
            if ((batch, sequence) in heldout) == (args.router_pilot == "heldout")
        ]
    if args.gpu_weight_budgets is None:
        args.gpu_weight_budgets = [1572864, 1048576] if args.router_pilot else []
    if args.output is None:
        args.output = (
            Path("results/raw/router_pilot") / args.router_pilot
            if args.router_pilot else Path("results/raw/block")
        )
    if any(not 0 <= fraction <= 1 for fraction in args.splits):
        parser.error("--splits must be between 0 and 1")
    if any(budget < 0 for budget in args.gpu_weight_budgets):
        parser.error("--gpu-weight-budgets must be nonnegative")
    if args.shape is None:
        args.shape = [(1, 128, 256, 1024), (16, 1, 256, 1024)]

    samples, summaries = sweep(args)
    args.output.mkdir(parents=True, exist_ok=True)
    sample_fields = (
        "batch", "sequence", "hidden", "expansion", "seed", "cpu_fraction",
        "cpu_rows", "gpu_rows", "mode", "gpu_weight_budget_bytes",
        "cpu_mlp_features", "gpu_mlp_features", "cpu_mlp_weight_bytes",
        "gpu_mlp_weight_bytes", "mlp_transfer_bytes_est",
        "sample", "order_in_round", "latency_ms",
    )
    for name, fields, rows in (
        ("samples.csv", sample_fields, samples),
        ("summary.csv", list(summaries[0]), summaries),
    ):
        with (args.output / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(f"Wrote {len(samples)} samples and {len(summaries)} configurations to {args.output}")
    return int(any(row["status"] != "ok" for row in summaries))


if __name__ == "__main__":
    raise SystemExit(main())
