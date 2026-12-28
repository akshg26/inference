"""Evaluate saved test workloads or route and execute one MAX transformer block."""

import argparse
import math
import subprocess
from pathlib import Path

from src.scheduler.evaluate import evaluate
from src.scheduler.router import CHECKPOINT, rank

ROOT = Path(__file__).resolve().parent


def parse_shape(value):
    try:
        shape = tuple(int(d) for d in value.lower().split("x"))
        if len(shape) == 4 and min(shape) > 0:
            return shape
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Expected four positive integers, e.g. 6x384x512x2048")


def online(shape, budget_mb):
    budget = None if budget_mb is None else int(budget_mb * 2**20)
    ranked = rank(shape, budget)
    score, row = ranked[0]
    weights = row["mode"] == "weight_budget"
    strategy = {"gpu_only": "GPU only", "row_split": "Row split",
                "weight_budget": "Weight split"}[row["mode"]]
    unit = "features" if weights else "rows"
    field = "mlp_features" if weights else "rows"
    cpu, gpu = row[f"cpu_{field}"], row[f"gpu_{field}"]
    print("Input workload (batch × sequence × hidden × expansion)")
    print("  " + " × ".join(map(str, shape)))
    print("\nRouter decision")
    if budget is not None:
        print(f"  GPU MLP weights    {row['gpu_mlp_weight_bytes']/2**20:g} / {budget_mb:g} MiB")
    print(f"  Candidates         {len(ranked)}")
    print(f"  Strategy           {strategy}")
    print(f"  CPU allocation     {cpu/(cpu+gpu):.1%} ({cpu} {unit})")
    print(f"  GPU allocation     {gpu/(cpu+gpu):.1%} ({gpu} {unit})")
    print(f"  Predicted p50      {score:.3f} ms")
    setting = (["--budget", str(row["gpu_mlp_weight_bytes"])] if weights
               else ["--fraction", str(row["cpu_fraction"])])
    print("\nMAX execution", flush=True)
    subprocess.run(["pixi", "run", "--locked", "python", "-m", "benchmarks.run_selected",
                    *map(str, shape), "--seed", "0", *setting], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true", help="evaluate all saved test shapes")
    mode.add_argument("--online", action="store_true", help="route and execute a synthetic block")
    parser.add_argument("--shape", type=parse_shape, metavar="BxTxHxE")
    parser.add_argument("--budget-mb", type=float, help="logical GPU MLP weight limit in MiB")
    args = parser.parse_args()
    if args.offline and (args.shape is not None or args.budget_mb is not None):
        parser.error("--shape and --budget-mb apply only to --online")
    if args.online and args.shape is None:
        parser.error("--online requires --shape BxTxHxE")
    if args.budget_mb is not None and (not math.isfinite(args.budget_mb) or args.budget_mb < 0):
        parser.error("--budget-mb must be finite and nonnegative")
    try:
        if args.offline:
            evaluate(CHECKPOINT, ROOT / "results/raw/scheduler/test")
        else:
            online(args.shape, args.budget_mb)
    except (ValueError, OverflowError, FileNotFoundError) as error:
        parser.error(str(error))
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None


if __name__ == "__main__":
    main()
