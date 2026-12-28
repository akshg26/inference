"""Execute one selected fixture in the MAX environment without importing PyTorch."""

import argparse
from time import perf_counter

import numpy as np

from src.runtime.transformer import make_block_fixture, prepare_block_runner, reference_block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", nargs=4, type=int)
    parser.add_argument("--seed", type=int, required=True)
    placement = parser.add_mutually_exclusive_group(required=True)
    placement.add_argument("--budget", type=int)
    placement.add_argument("--fraction", type=float, default=0.0)
    args = parser.parse_args()
    x, weights = make_block_fixture(*args.shape, seed=args.seed)
    expected = reference_block(x, weights).output
    start = perf_counter()
    run = prepare_block_runner(x, weights, cpu_fraction=args.fraction,
                               gpu_weight_budget_bytes=args.budget)
    ready = perf_counter()
    for _ in range(5):
        actual = run()
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-4)
    samples = []
    for _ in range(30):
        start_call = perf_counter()
        actual = run()
        samples.append((perf_counter() - start_call) * 1000)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-4)
    print(f"  Output shape       {actual.shape}")
    print("  Correctness        PASS (NumPy)")
    print(f"  Graph setup        {ready-start:.3f} s")
    print(f"  Warm p50           {np.median(samples):.3f} ms (30 calls)")


if __name__ == "__main__":
    main()
