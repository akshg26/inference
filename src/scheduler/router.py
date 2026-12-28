"""Generate and score float32 MAX block placements without timing data."""

from pathlib import Path

import torch

from src.runtime.partition import partition_rows
from .dataset import candidate_features
from .model import predict_ms

CHECKPOINT = Path(__file__).resolve().parents[2] / "results/latency_predictor_log_gpu_weighted_4.pt"


def candidates(shape, budget=None):
    """Use the training grid, deduplicating integer allocations on small shapes."""
    if len(shape) != 4 or any(type(d) is not int or d <= 0 for d in shape):
        raise ValueError("Expected four positive integers BxTxHxE")
    if budget is not None and budget < 0:
        raise ValueError("Budget must be nonnegative")
    batch, sequence, hidden, expansion = shape
    rows = batch * sequence
    common = dict(batch=batch, sequence=sequence, hidden=hidden, expansion=expansion)
    # Both float32 projections use H weights per expansion feature.
    feature_bytes = 8 * hidden
    full = feature_bytes * expansion
    if budget is None or budget >= full:
        seen = set()
        for i in range(8):
            fraction = i / 8
            cpu, gpu = partition_rows(rows, fraction)
            if len(cpu) in seen:
                continue
            seen.add(len(cpu))
            yield dict(common, mode="row_split" if cpu else "gpu_only",
                       cpu_fraction=fraction, cpu_rows=len(cpu), gpu_rows=len(gpu),
                       cpu_mlp_features=expansion if cpu else 0, gpu_mlp_features=expansion,
                       gpu_mlp_weight_bytes=full, mlp_transfer_bytes_est=len(cpu)*feature_bytes)

    # Round CPU shares up so an indivisible feature never exceeds its GPU cap.
    for count in sorted({(i * expansion + 7) // 8 for i in range(1, 9)}):
        remaining = (expansion - count) * feature_bytes
        if budget is None or remaining <= budget:
            yield dict(common, mode="weight_budget", cpu_rows=rows,
                       gpu_rows=rows if remaining else 0, cpu_mlp_features=count,
                       gpu_mlp_features=expansion-count, gpu_mlp_weight_bytes=remaining,
                       mlp_transfer_bytes_est=rows*feature_bytes)


def rank(shape, budget=None):
    placements = list(candidates(shape, budget))
    x = torch.tensor([candidate_features(row) for row in placements], dtype=torch.float32)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    scores = predict_ms(checkpoint, x)
    return sorted(zip(scores.tolist(), placements), key=lambda pair: pair[0])
