"""Prepare split MAX matmul execution by activation rows."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .device_matmul import prepare_device_matmul
from .partition import partition_rows


def prepare_runner(
    x: np.ndarray,
    w: np.ndarray,
    cpu_fraction: float,
    *,
    concurrent: bool = False,
) -> Callable[[], np.ndarray]:
    """Prepare a callable returning the completed host result in row order.

    Start with float32. Reject incompatible matrix shapes before preparing
    either graph. Use only the devices with nonempty row ranges.
    """

    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[0]:
        raise ValueError("X and W must be matrices with X columns equal to W rows.")
    if x.dtype != np.float32 or w.dtype != np.float32:
        raise ValueError("X and W must use float32.")

    cpu_rows_range, gpu_rows_range = partition_rows(x.shape[0], cpu_fraction)
    x_cpu = x[cpu_rows_range.start:cpu_rows_range.stop]
    x_gpu = x[gpu_rows_range.start:gpu_rows_range.stop]

    if not cpu_rows_range:
        return prepare_device_matmul("gpu", x_gpu, w, stage_inputs=False)
    if not gpu_rows_range:
        return prepare_device_matmul("cpu", x_cpu, w, stage_inputs=False)

    cpu_run = prepare_device_matmul("cpu", x_cpu, w, stage_inputs=False)
    gpu_run = prepare_device_matmul("gpu", x_gpu, w, stage_inputs=False)

    def run() -> np.ndarray:
        if concurrent:
            with ThreadPoolExecutor(max_workers=1) as worker:
                gpu_future = worker.submit(gpu_run)
                cpu_output = cpu_run()
                gpu_output = gpu_future.result()
        else:
            cpu_output = cpu_run()
            gpu_output = gpu_run()
        return np.concatenate((cpu_output, gpu_output), axis=0)

    return run


