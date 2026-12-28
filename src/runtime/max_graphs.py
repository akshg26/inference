"""MAX device discovery and matmul graph compilation."""

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from max.driver import Device
    from max.engine import Model


def select_device(target: str) -> "Device":
    from max.driver import Accelerator, CPU, accelerator_count

    if target == "cpu":
        return CPU()
    if target != "gpu":
        raise ValueError(f"Unknown device: {target}")
    if accelerator_count() == 0:
        raise RuntimeError("MAX reports no accelerator in this process.")
    return Accelerator(0)


def compile_matmul(device: "Device", m: int, k: int, n: int) -> "Model":
    """Compile a float32 graph taking (m, k) and (k, n), returning (m, n)."""
    from max.dtype import DType
    from max.engine import InferenceSession
    from max.graph import DeviceRef, Graph, TensorType

    device_ref = DeviceRef.from_device(device)
    activation = TensorType(DType.float32, [m, k], device=device_ref)
    weight = TensorType(DType.float32, [k, n], device=device_ref)

    with Graph("matmul", input_types=[activation, weight]) as graph:
        activation, weight = graph.inputs
        out = activation @ weight
        graph.output(out)

    session = InferenceSession(devices=[device])
    return session.load(graph)
