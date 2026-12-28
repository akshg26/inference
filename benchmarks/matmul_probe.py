"""CLI and reference runners for MAX CPU/GPU matmul feasibility."""

import argparse
import platform
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from time import perf_counter

import numpy as np

from src.runtime.device_matmul import prepare_device_matmul


def make_fixture(m: int, k: int, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    return (
        rng.standard_normal((m, k), dtype=np.float32),
        rng.standard_normal((k, n), dtype=np.float32),
    )


def check_result(x: np.ndarray, w: np.ndarray, output: np.ndarray) -> None:
    """Check output shape, float32 dtype, and parity with a NumPy reference."""
    reference = x @ w
    if output.shape != reference.shape or output.dtype != np.float32:
        raise AssertionError(
            f"Expected float32 {reference.shape}, got {output.dtype} {output.shape}"
        )
    # Different float32 reduction orders can leave larger errors near zero.
    np.testing.assert_allclose(output, reference, rtol=1e-4, atol=2e-4)


def prepare_runner(
    mode: str, x: np.ndarray, w: np.ndarray, cpu_rows: int, *, stage_inputs: bool = False
) -> Callable[[], np.ndarray]:
    """Prepare graphs and return a callable producing a completed host result.

    With staged inputs, input transfers finish during preparation.
    Output transfers and assembly still happen in the callable.
    """
    if mode == "hybrid":
        m = x.shape[0]
        if not 0 < cpu_rows < m:
            raise ValueError("Hybrid mode requires 0 < cpu_rows < M.")
        gpu_run = prepare_device_matmul("gpu", x[cpu_rows:], w, stage_inputs=stage_inputs)
        cpu_run = prepare_device_matmul("cpu", x[:cpu_rows], w, stage_inputs=stage_inputs)

        def run_hybrid() -> np.ndarray:
            with ThreadPoolExecutor(max_workers=1) as worker:
                if stage_inputs:
                    start = Barrier(2)

                    def run_gpu_when_ready() -> np.ndarray:
                        start.wait(timeout=10)
                        return gpu_run()

                    gpu_result = worker.submit(run_gpu_when_ready)
                    start.wait(timeout=10)
                else:
                    gpu_result = worker.submit(gpu_run)
                cpu_output = cpu_run()
                return np.concatenate((cpu_output, gpu_result.result()), axis=0)

        return run_hybrid

    return prepare_device_matmul(mode, x, w, stage_inputs=stage_inputs)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu", "gpu", "hybrid"), default="cpu")
    parser.add_argument("--m", type=positive_int, default=128)
    parser.add_argument("--k", type=positive_int, default=512)
    parser.add_argument("--n", type=positive_int, default=512)
    parser.add_argument("--cpu-rows", type=positive_int)
    parser.add_argument("--repeat", type=positive_int, default=1)
    parser.add_argument(
        "--stage-inputs", action="store_true", help="finish input transfers before running"
    )
    parser.add_argument("--environment", action="store_true")
    return parser


def describe_environment() -> None:
    from max.driver import accelerator_count

    print(f"Host: {platform.platform()}", flush=True)
    subprocess.run([str(Path(sys.executable).with_name("max")), "--version"], check=False)
    print(f"MAX accelerators: {accelerator_count()}", flush=True)
    for command in (
        ["sysctl", "hw.physicalcpu", "hw.memsize"],
        ["xcodebuild", "-version"],
        ["xcrun", "--find", "metal"],
        ["system_profiler", "SPDisplaysDataType"],
    ):
        subprocess.run(command, check=False)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.environment:
        describe_environment()
        return 0
    if args.mode == "hybrid" and (
        args.cpu_rows is None or args.cpu_rows >= args.m
    ):
        parser.error("hybrid mode requires --cpu-rows between 1 and M - 1")

    x, w = make_fixture(args.m, args.k, args.n)
    try:
        prepare_start = perf_counter()
        run = prepare_runner(
            args.mode, x, w, args.cpu_rows or 0, stage_inputs=args.stage_inputs
        )
        print(f"Preparation: {(perf_counter() - prepare_start) * 1000:.3f} ms")
        check_result(x, w, run())  # Warm up and validate outside timed samples.
        for sample in range(1, args.repeat + 1):
            start = perf_counter()
            output = run()
            elapsed_ms = (perf_counter() - start) * 1000
            check_result(x, w, output)
            print(f"{args.mode} sample {sample}: {elapsed_ms:.3f} ms")
    except (RuntimeError, ValueError, AssertionError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
