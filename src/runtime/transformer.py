"""Reference computation and integration exercise for a tiny decoder block."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BlockWeights:
    query: np.ndarray
    key: np.ndarray
    value: np.ndarray
    attention_out: np.ndarray
    up: np.ndarray
    down: np.ndarray


@dataclass(frozen=True)
class BlockOutputs:
    after_attention: np.ndarray
    mlp_output: np.ndarray
    output: np.ndarray


def make_block_fixture(
    batch: int, sequence: int, hidden: int, expansion: int, *, seed: int = 0
) -> tuple[np.ndarray, BlockWeights]:
    """Create seeded float32 activations and fan-in-scaled projection weights."""
    rng = np.random.default_rng(seed)

    def weight(inputs: int, outputs: int) -> np.ndarray:
        return rng.standard_normal((inputs, outputs), dtype=np.float32) / np.float32(
            np.sqrt(inputs)
        )

    x = rng.standard_normal((batch, sequence, hidden), dtype=np.float32)
    return x, BlockWeights(
        query=weight(hidden, hidden),
        key=weight(hidden, hidden),
        value=weight(hidden, hidden),
        attention_out=weight(hidden, hidden),
        up=weight(hidden, expansion),
        down=weight(expansion, hidden),
    )


def layer_norm(x: np.ndarray) -> np.ndarray:
    """Normalize each token over hidden features with fixed unit gain."""
    centered = x - x.mean(axis=-1, keepdims=True)
    variance = (centered * centered).mean(axis=-1, keepdims=True)
    return centered / np.sqrt(variance + np.float32(1e-5))


def reference_block(x: np.ndarray, weights: BlockWeights) -> BlockOutputs:
    """Compute single-head causal attention and a pre-normalized ReLU MLP."""
    # Normalize each token's features, then project to queries, keys, and
    # values. All three keep the shape [batch, sequence, hidden].
    normalized = layer_norm(x)
    query = normalized @ weights.query
    key = normalized @ weights.key
    value = normalized @ weights.value

    # Score each query token against each key token within its sequence.
    # The result is [batch, query position, key position]. Scaling keeps
    # dot products from growing with the hidden width.
    scores = (query @ key.swapaxes(-2, -1)) / np.float32(np.sqrt(x.shape[-1]))

    # Allow each query to see itself and earlier tokens. Future tokens
    # get a score of negative infinity, which becomes zero after softmax.
    positions = np.arange(x.shape[1])
    causal = positions[:, None] >= positions[None, :]
    scores = np.where(causal, scores, np.float32(-np.inf))

    # Apply softmax over key positions. Subtracting the largest score
    # before exponentiating avoids overflow.
    probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)

    # Mix the values using those probabilities, project the mixture,
    # and add it back to the original input through the residual.
    after_attention = x + (probabilities @ value) @ weights.attention_out

    # The MLP works on each token independently. Normalize its features,
    # expand hidden to expansion, apply ReLU, then project back to hidden.
    mlp_output = np.maximum(layer_norm(after_attention) @ weights.up, 0) @ weights.down

    # Add the MLP contribution to the attention residual. Return both
    # intermediate tensors so a MAX parity check can locate a mismatch.
    return BlockOutputs(after_attention, mlp_output, after_attention + mlp_output)


def _build_block_graph(
    shape: tuple[int, int, int],
    weights: BlockWeights,
    device,
    cpu_rows: int,
    *,
    cpu_features: int = 0,
    return_intermediates: bool = False,
):
    from max.dtype import DType
    from max.graph import DeviceRef, Graph, TensorType, ops
    from .partition import split_mlp_weights

    if cpu_features and cpu_rows:
        raise ValueError("Choose either a row split or a feature split.")
    if cpu_features:
        cpu_weights, gpu_weights = split_mlp_weights(weights.up, weights.down, cpu_features)

    batch, sequence, hidden = shape
    row_count = batch * sequence
    host = DeviceRef.CPU()
    positions = np.arange(sequence)
    causal = positions[:, None] >= positions[None, :]
    gain = np.ones(hidden, dtype=np.float32)
    bias = np.zeros(hidden, dtype=np.float32)

    def constant(array, target):
        return ops.constant(np.ascontiguousarray(array), device=target)

    def normalize(activation):
        return ops.layer_norm(
            activation, constant(gain, device), constant(bias, device), 1e-5
        )

    def mlp(rows, target, up, down):
        expanded = rows @ constant(up, target)
        return ops.relu(expanded) @ constant(down, target)

    activation = TensorType(DType.float32, shape, device=device)
    with Graph("decoder_block", input_types=[activation]) as graph:
        x, = graph.inputs
        normalized = normalize(x)
        value = normalized @ constant(weights.value, device)
        # A single token has one eligible key, with attention probability 1.
        mixed_values = value
        if sequence > 1:
            query = normalized @ constant(weights.query, device)
            key = normalized @ constant(weights.key, device)
            scale = float(np.float32(np.sqrt(hidden)))
            scores = (query @ ops.transpose(key, -2, -1)) / scale
            masked = ops.where(constant(causal, device), scores, float("-inf"))
            probabilities = ops.softmax(masked, axis=-1)
            mixed_values = probabilities @ value
        attended = mixed_values @ constant(weights.attention_out, device)
        after_attention = x + attended

        mlp_input = normalize(after_attention)
        if cpu_features:
            # Each device contributes to every token and output feature.
            mlp_output = mlp(mlp_input.to(host), host, *cpu_weights).to(device)
            if cpu_features < weights.up.shape[1]:
                mlp_output = mlp_output + mlp(mlp_input, device, *gpu_weights)
        elif cpu_rows:
            rows = ops.reshape(mlp_input, (row_count, hidden))
            cpu_output = mlp(rows[:cpu_rows].to(host), host, weights.up, weights.down).to(device)
            mlp_rows = cpu_output
            if cpu_rows < row_count:
                gpu_output = mlp(rows[cpu_rows:], device, weights.up, weights.down)
                mlp_rows = ops.concat([cpu_output, gpu_output], axis=0)
            mlp_output = ops.reshape(mlp_rows, shape)
        else:
            mlp_output = mlp(mlp_input, device, weights.up, weights.down)

        output = after_attention + mlp_output
        if return_intermediates:
            graph.output(after_attention, mlp_output, output)
        else:
            graph.output(output)
    return graph


def prepare_block_runner(
    x: np.ndarray,
    weights: BlockWeights,
    *,
    cpu_fraction: float = 0.0,
    gpu_weight_budget_bytes: int | None = None,
) -> Callable[[], np.ndarray]:
    """Compile once and return a runner producing a completed host result.

    cpu_fraction splits token rows. A GPU budget splits expansion features
    and covers only the logical bytes of the two MLP weight matrices.
    """
    from .partition import cpu_features_for_budget, partition_rows

    if x.ndim != 3 or any(size == 0 for size in x.shape) or x.dtype != np.float32:
        raise ValueError("X must be a nonempty float32 array shaped [batch, sequence, hidden].")

    batch, sequence, hidden = x.shape
    cpu_rows, _ = partition_rows(batch * sequence, cpu_fraction)
    projection_shape = (hidden, hidden)
    if any(
        weight.shape != projection_shape or weight.dtype != np.float32
        for weight in (weights.query, weights.key, weights.value, weights.attention_out)
    ):
        raise ValueError("Attention weights must be float32 arrays shaped [hidden, hidden].")
    if (
        weights.up.ndim != 2
        or weights.up.shape[0] != hidden
        or weights.up.shape[1] == 0
        or weights.down.shape != (weights.up.shape[1], hidden)
        or weights.up.dtype != np.float32
        or weights.down.dtype != np.float32
    ):
        raise ValueError("MLP weights must be compatible float32 up and down projections.")

    cpu_features = 0
    if gpu_weight_budget_bytes is not None:
        if cpu_fraction != 0:
            raise ValueError("Choose either cpu_fraction or gpu_weight_budget_bytes.")
        cpu_features = cpu_features_for_budget(weights.up, weights.down, gpu_weight_budget_bytes)

    from max.driver import Buffer, CPU
    from max.engine import InferenceSession
    from max.graph import DeviceRef

    from .max_graphs import select_device

    gpu = select_device("gpu")
    host = CPU()
    graph = _build_block_graph(
        x.shape, weights, DeviceRef.from_device(gpu), len(cpu_rows), cpu_features=cpu_features
    )
    session = InferenceSession(devices=[host, gpu] if cpu_rows or cpu_features else [gpu])
    model = session.load(graph)
    activation = Buffer.from_numpy(np.ascontiguousarray(x)).to(gpu)
    gpu.synchronize()

    def run() -> np.ndarray:
        output, = model.execute(activation)
        return output.to(host).to_numpy()

    return run
