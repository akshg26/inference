"""Load benchmark summaries into scheduler examples."""

import csv
from math import isfinite
from pathlib import Path


def candidate_features(row: dict) -> list[float]:
    """Build identical features for benchmark rows and unmeasured placements."""
    batch = int(row["batch"])
    sequence = int(row["sequence"])
    hidden = int(row["hidden"])
    expansion = int(row["expansion"])
    cpu_rows = int(row["cpu_rows"])
    gpu_rows = int(row["gpu_rows"])
    cpu_features = int(row["cpu_mlp_features"])
    gpu_features = int(row["gpu_mlp_features"])
    transfer_bytes = int(row["mlp_transfer_bytes_est"])
    gpu_only = int(row["mode"] == "gpu_only")

    if min(batch, sequence, hidden, expansion) <= 0:
        raise ValueError("Workload dimensions must be positive")
    if min(cpu_rows, gpu_rows, cpu_features, gpu_features, transfer_bytes) < 0:
        raise ValueError("Device counts and transfer bytes must be nonnegative")

    mode = row["mode"]
    weight_split = int(mode == "weight_budget")
    if mode == "gpu_only":
        cpu_fraction = 0.0
    elif mode == "row_split":
        cpu_fraction = cpu_rows / (batch * sequence)
    elif mode == "weight_budget":
        cpu_fraction = cpu_features / expansion
    else:
        raise ValueError(f"Unknown split mode: {mode!r}")

    cpu_flops = 4 * cpu_rows * hidden * cpu_features
    gpu_flops = 4 * gpu_rows * hidden * gpu_features
    return [
        batch,
        sequence,
        hidden,
        expansion,
        cpu_fraction,
        weight_split,
        cpu_flops,
        gpu_flops,
        transfer_bytes,
        gpu_only
    ]


def parse_example(row: dict[str, str]) -> tuple[list[float], float]:
    target = float(row["p50_ms"])
    if not isfinite(target) or target <= 0:
        raise ValueError("p50_ms must be finite and positive")
    return candidate_features(row), target


def load_partition(path: Path) -> tuple[list[list[float]], list[float]]:
    """Read one combined partition summary and return features and targets."""

    features, targets = [], []
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["status"] != "ok":
                continue

            row_features, row_target = parse_example(row)
            features.append(row_features)
            targets.append(row_target)
    return features, targets
