"""Evaluate a latency checkpoint on the available held-out benchmark results."""

import argparse
from pathlib import Path

import torch

from .model import predict_ms
from .training_data import load_tensors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--test-dir", type=Path, default=Path("results/raw/scheduler/test"))
    args = parser.parse_args()

    evaluate(args.checkpoint, args.test_dir, detailed=True)


def placement(row):
    if row[-1].item():
        return "GPU only"
    strategy = "features" if row[5].item() else "rows"
    return f"{row[4].item():.1%} CPU {strategy}"


def evaluate(checkpoint_path, directory, *, detailed=False):
    combined = directory / "summary.csv"
    # Per-shape files can be newer than the aggregate during a resumed sweep.
    summaries = sorted(directory.glob("*/summary.csv"))
    if not summaries and combined.is_file():
        summaries = [combined]
    if not summaries:
        raise ValueError(f"No test summaries found in {directory}")
    features, targets = zip(*(load_tensors(path) for path in summaries))
    x = torch.cat(features)
    y = torch.cat(targets).squeeze(1)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    predictions = predict_ms(checkpoint, x)

    errors = predictions - y
    shapes, shape_ids = torch.unique(x[:, :4], dim=0, return_inverse=True)
    print(f"Router evaluation | {len(shapes)} workloads | {len(y)} placements")
    print(f"{'Workload':20} {'Router choice':21} {'Fastest measured':21} Regret")
    regrets, gpu_regrets = [], []
    for index, shape in enumerate(shapes):
        mask = shape_ids == index
        rows, measured = x[mask], y[mask]
        selected = predictions[mask].argmin()
        best = measured.argmin()
        fastest = measured[best].item()
        regret = 100 * (measured[selected].item() / fastest - 1)
        regrets.append(regret)
        gpu = measured[rows[:, -1] == 1]
        if len(gpu) == 1:
            gpu_regrets.append(100 * (gpu.item() / fastest - 1))
        label = "x".join(str(int(dim)) for dim in shape.tolist())
        print(f"{label:20} {placement(rows[selected]):21} {placement(rows[best]):21} {regret:.2f}%")
    wins = regrets.count(0)
    print(f"\nRouter accuracy      {wins/len(regrets):.1%} ({wins}/{len(regrets)})")
    print(f"Mean regret          {sum(regrets)/len(regrets):.2f}%")
    if len(gpu_regrets) == len(regrets):
        print(f"Always-GPU regret    {sum(gpu_regrets)/len(regrets):.2f}%")
    print(f"Prediction MAE       {errors.abs().mean().item():.3f} ms")
    if detailed:
        print(f"Checkpoint epoch     {checkpoint['epoch']}")
        print(f"Worst regret         {max(regrets):.2f}%")
        print(f"Prediction RMSE      {errors.square().mean().sqrt().item():.3f} ms")


if __name__ == "__main__":
    main()
