"""Collect resumable scheduler profiles using the existing MAX block sweep."""

import argparse
import csv
from math import isfinite
from pathlib import Path
from time import perf_counter

from benchmarks.block_sweep import sweep
from benchmarks.matmul_probe import positive_int


def workloads(partition):
    if partition == "train":
        # 25 shapes with at least eight rows each keep all eight row counts distinct.
        # Each pair lists the sequence lengths for hidden widths 256 and 512.
        lengths_by_batch = {
            1: ((16, 128, 512), (64, 256)),
            2: ((32, 384), (16, 128, 512)),
            4: ((32, 256, 512), (64, 384)),
            8: ((1, 128), (32, 256, 512)),
            16: ((32, 128, 384), (1, 64)),
        }
        for batch, groups in lengths_by_batch.items():
            for hidden, sequences in zip((256, 512), groups, strict=True):
                for sequence in sequences:
                    yield batch, sequence, hidden, 4 * hidden
        return

    lengths = {
        "validation": (48, 192),
        "test": (96, 320),
    }
    for batch in (1, 2, 4, 8, 16):
        for sequence in lengths[partition]:
            for hidden in (256, 512):
                yield batch, sequence, hidden, 4 * hidden


def save_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


SPLITS = [i / 8 for i in range(1, 8)]
WARMUP, REPEAT = 5, 30


def complete(directory, shape):
    """Reject truncated caches, duplicate placements and missing timing rounds."""
    batch, sequence, _, expansion = shape
    expected = {("gpu_only", 0)}
    expected.update(("row_split", int(batch * sequence * f)) for f in SPLITS)
    expected.update(("weight_budget", int(expansion * f)) for f in [*SPLITS, 1])

    def key(row):
        if tuple(int(row[k]) for k in ("batch", "sequence", "hidden", "expansion")) != shape or int(row["seed"]) != 0:
            raise ValueError("Wrong workload")
        mode = row["mode"]
        return mode, int(row["cpu_mlp_features" if mode == "weight_budget" else "cpu_rows"])

    def positive(value):
        return isfinite(float(value)) and float(value) > 0

    try:
        with (directory / "summary.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        if len(rows) != len(expected) or {key(r) for r in rows} != expected:
            return False
        if any(r["status"] != "ok" or int(r["warmup_runs"]) != WARMUP
               or int(r["requested_samples"]) != REPEAT or not positive(r["p50_ms"])
               or not positive(r["p95_ms"]) for r in rows):
            return False
        missing = {(case, i) for case in expected for i in range(1, REPEAT + 1)}
        with (directory / "samples.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                if not positive(row["latency_ms"]):
                    return False
                missing.remove((key(row), int(row["sample"])))
        return not missing
    except (FileNotFoundError, KeyError, TypeError, ValueError, csv.Error):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", choices=("train", "validation", "test"))
    parser.add_argument("--limit", type=positive_int, help="Process only the first N shapes.")
    parser.add_argument("--output", type=Path, default=Path("results/raw/scheduler"))
    args = parser.parse_args()
    output = args.output / args.partition
    output.mkdir(parents=True, exist_ok=True)
    all_shapes = list(workloads(args.partition))
    shapes = all_shapes[:args.limit]
    splits = SPLITS
    failed = False
    started = perf_counter()
    completed = 0
    pending = []
    for shape in shapes:
        directory = output / "x".join(map(str, shape))
        directory.mkdir(exist_ok=True)
        if complete(directory, shape):
            print(f"Already complete: {shape}")
            continue
        pending.append((shape, directory))

    for shape, directory in pending:
        print(f"Shape {completed + 1}/{len(pending)}: {shape}", flush=True)
        _, _, hidden, expansion = shape
        # Both float32 MLP matrices together use 8 * hidden * expansion bytes.
        budgets = [int(8 * hidden * expansion * (1 - f)) for f in splits]
        budgets.append(0)
        settings = argparse.Namespace(
            shape=[shape], splits=splits, gpu_weight_budgets=budgets,
            seed=0, warmup=WARMUP, repeat=REPEAT,
        )
        samples, summaries = sweep(settings)
        if samples:
            save_csv(directory / "samples.csv", samples)
        save_csv(directory / "summary.csv", summaries)
        if not complete(directory, shape):
            print(f"Incomplete shape: {shape}. Inspect {directory} and retry.")
            failed = True
        completed += 1
        elapsed = perf_counter() - started
        remaining = elapsed / completed * (len(pending) - completed)
        print(f"Completed {completed}/{len(pending)} new shapes. "
              f"Estimated time remaining {remaining / 60:.1f} min.", flush=True)

    # Include earlier completed shapes when extending a partial collection.
    combined = []
    for shape in all_shapes:
        path = output / "x".join(map(str, shape)) / "summary.csv"
        if not complete(path.parent, shape):
            continue
        with path.open(newline="") as file:
            combined.extend(csv.DictReader(file))
    if combined:
        save_csv(output / "summary.csv", combined)
    else:
        print("No complete shapes. Do not use any previous combined summary.")
        return 1
    print(f"Saved {len(combined)} configurations to {output / 'summary.csv'}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
