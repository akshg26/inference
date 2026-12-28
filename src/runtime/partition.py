"""Partition activation rows or MLP expansion features between CPU and GPU."""

import numpy as np


def partition_rows(
    m: int, cpu_fraction: float
) -> tuple[range, range]:
    """Return contiguous CPU and GPU ranges covering the rows in order.

    M must be positive and the fraction must be finite and in [0, 1].
    Round the CPU allocation down to a whole row.
    """

    if m <= 0:
        raise ValueError("M must be positive.")
    if not 0 <= cpu_fraction <= 1:
        raise ValueError("CPU fraction must be finite and between 0 and 1.")

    cpu_rows = int(m * cpu_fraction)
    return range(cpu_rows), range(cpu_rows, m)


def split_mlp_weights(
    up: np.ndarray, down: np.ndarray, cpu_features: int
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return (cpu_up, cpu_down), (gpu_up, gpu_down) for a feature split.

    For up[H, E] and down[E, H], assign the first cpu_features expansion
    features to the CPU. Allow empty slices at either endpoint.
    """
    if up.ndim != 2 or down.shape != up.shape[::-1]:
        raise ValueError("Expected up[H, E] and down[E, H] matrices.")
    expansion = up.shape[1]
    if isinstance(cpu_features, bool) or not isinstance(cpu_features, (int, np.integer)):
        raise TypeError("cpu_features must be an integer feature count.")
    if not 0 <= cpu_features <= expansion:
        raise ValueError(f"cpu_features must be between 0 and {expansion}, inclusive.")

    up_cpu = up[:, :cpu_features]
    up_gpu = up[:, cpu_features:]

    down_cpu = down[:cpu_features, :]
    down_gpu = down[cpu_features:, :]

    return ((up_cpu, down_cpu), (up_gpu, down_gpu))


def cpu_features_for_budget(
    up: np.ndarray, down: np.ndarray, gpu_weight_budget_bytes: int
) -> int:
    """Return the minimum CPU feature count for a GPU MLP weight budget.

    Count the logical bytes in the up and down matrices. The caller reserves
    memory separately for activations, other weights, and runtime allocations.
    """
    if up.ndim != 2 or down.shape != up.shape[::-1]:
        raise ValueError("Expected up[H, E] and down[E, H] matrices.")
    if isinstance(gpu_weight_budget_bytes, bool) or not isinstance(
        gpu_weight_budget_bytes, (int, np.integer)
    ):
        raise TypeError("gpu_weight_budget_bytes must be an integer byte count.")
    if gpu_weight_budget_bytes < 0:
        raise ValueError("gpu_weight_budget_bytes must be nonnegative.")

    hidden, expansion = up.shape
    bytes_per_feature = hidden * (up.itemsize + down.itemsize)
    if bytes_per_feature == 0:
        return 0

    gpu_features = min(expansion, int(gpu_weight_budget_bytes) // bytes_per_feature)
    return expansion - gpu_features
