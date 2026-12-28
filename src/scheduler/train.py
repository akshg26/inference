"""Checkpoint 4 exercise for training the CPU latency predictor."""

import argparse
import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import torch
import yaml
from torch import Tensor, nn
from torch.optim import Adam, Optimizer

from .model import FEATURES, LatencyPredictor
from .training_data import prepare_training_data


PROJECT_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TrainingConfig:
    data_dir: Path
    epochs: int
    learning_rate: float
    gpu_only_weight: float
    checkpoint: Path

    @classmethod
    def load(cls, path: Path) -> "TrainingConfig":
        with path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
        if not isinstance(config, dict):
            raise ValueError("Training config must be a YAML mapping")
        settings = cls(**config)
        if type(settings.epochs) is not int or settings.epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        for name, value in (
            ("learning_rate", settings.learning_rate),
            ("gpu_only_weight", settings.gpu_only_weight),
        ):
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        return cls(
            data_dir=PROJECT_DIR / settings.data_dir,
            epochs=settings.epochs,
            learning_rate=settings.learning_rate,
            gpu_only_weight=settings.gpu_only_weight,
            checkpoint=PROJECT_DIR / settings.checkpoint,
        )


def train_step(
    model: nn.Module, x: Tensor, y: Tensor, weights: Tensor, optimizer: Optimizer
) -> float:
    """Update the model once on the full training partition and return weighted log MSE."""
    model.train()
    optimizer.zero_grad()
    predicted_log_ms = model(x)

    squared_errors = (predicted_log_ms - torch.log(y)).square()
    loss = (weights * squared_errors).sum() / weights.sum()

    loss.backward()
    optimizer.step()
    return loss.item()


def validation_mse(model: nn.Module, x: Tensor, y: Tensor, loss_fn: nn.Module) -> float:
    """Evaluate the full validation partition and return unweighted log MSE."""
    model.eval()
    with torch.no_grad():
        predicted_log_ms = model(x)
        loss = loss_fn(predicted_log_ms, torch.log(y))

    return loss.item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "configs" / "training.yaml")
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    try:
        config = TrainingConfig.load(args.config)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(f"{args.config}: {error}")

    (x_train, y_train), (x_val, y_val), mean, scale = prepare_training_data(config.data_dir)
    for name, x, y in (("train", x_train, y_train), ("validation", x_val, y_val)):
        if x.shape != (len(y), len(FEATURES)) or y.shape != (len(x), 1):
            raise ValueError(f"Unexpected {name} shapes: {tuple(x.shape)}, {tuple(y.shape)}")
        print(f"{name}: inputs {tuple(x.shape)}, targets {tuple(y.shape)}")
    if args.check_data:
        return

    train_summary = config.data_dir / "train" / "summary.csv"
    with train_summary.open(newline="", encoding="utf-8") as file:
        train_weights = y_train.new_tensor([
            [config.gpu_only_weight if row["mode"] == "gpu_only" else 1.0]
            for row in csv.DictReader(file)
            if row["status"] == "ok"
        ])
    if train_weights.shape != y_train.shape:
        raise ValueError("Training weights must match the training target shape")

    torch.manual_seed(0)
    model = LatencyPredictor()
    loss_fn = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=config.learning_rate)
    best_val_loss = float("inf")
    for epoch in range(1, config.epochs + 1):
        train_loss = train_step(model, x_train, y_train, train_weights, optimizer)
        val_loss = validation_mse(model, x_val, y_val, loss_fn)
        print(f"epoch {epoch}: weighted train log MSE {train_loss:.4f}, validation log MSE {val_loss:.4f}")
        if val_loss < best_val_loss:
            config.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "features": FEATURES,
                    "mean": mean,
                    "scale": scale,
                    "epoch": epoch,
                    "target_transform": "log_p50_ms",
                    "validation_log_mse": val_loss,
                    "gpu_only_weight": config.gpu_only_weight,
                },
                config.checkpoint,
            )
            best_val_loss = val_loss


if __name__ == "__main__":
    main()
