"""Prepare and execute a matmul on a single MAX device."""

from collections.abc import Callable

import numpy as np

from .max_graphs import compile_matmul, select_device


def prepare_device_matmul(
    target: str, x: np.ndarray, w: np.ndarray, *, stage_inputs: bool = False
) -> Callable[[], np.ndarray]:
    """Compile once and return a callable producing a completed host result."""
    m, k = x.shape
    weight_rows, n = w.shape
    if k != weight_rows:
        raise ValueError("X columns must equal W rows.")

    from max.driver import Buffer, CPU

    host = CPU()
    device = select_device(target)
    model = compile_matmul(device, m, k, n)

    def prepare_inputs() -> list[Buffer]:
        inputs = [Buffer.from_numpy(np.ascontiguousarray(array)) for array in (x, w)]
        if target == "gpu":
            inputs = [buffer.to(device) for buffer in inputs]
        return inputs

    staged_inputs = prepare_inputs() if stage_inputs else None
    if stage_inputs and target == "gpu":
        device.synchronize()

    def run() -> np.ndarray:
        inputs = staged_inputs if staged_inputs is not None else prepare_inputs()
        output, = model.execute(*inputs)
        if target == "gpu":
            output = output.to(host)
        return output.to_numpy()

    return run
