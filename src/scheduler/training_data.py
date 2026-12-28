"""Prepare scheduler benchmark summaries for latency model training."""

from pathlib import Path

import torch
from torch import Tensor

from .dataset import load_partition


def load_tensors(summary_path: Path) -> tuple[Tensor, Tensor]:
    """Load CPU float32 features [N, 10] and median latencies [N, 1]."""
    features, targets = load_partition(summary_path)
    if not features:
        raise ValueError(f"No successful benchmark rows in {summary_path}")
    return (
        torch.tensor(features, dtype=torch.float32, device="cpu"),
        torch.tensor(targets, dtype=torch.float32, device="cpu").unsqueeze(1),
    )


def prepare_training_data(
    scheduler_dir: Path,
) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor], Tensor, Tensor]:
    """Return normalized train and validation pairs, then feature mean and scale."""
    x_train, y_train = load_tensors(scheduler_dir / "train" / "summary.csv")
    x_val, y_val = load_tensors(scheduler_dir / "validation" / "summary.csv")

    mean = x_train.mean(dim=0)
    scale = x_train.std(dim=0, unbiased=False)
    scale = torch.where(scale == 0, 1.0, scale)

    train = ((x_train - mean) / scale, y_train)
    validation = ((x_val - mean) / scale, y_val)
    return train, validation, mean, scale
