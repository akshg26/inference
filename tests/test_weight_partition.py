import unittest

import numpy as np

from src.runtime.partition import cpu_features_for_budget, split_mlp_weights


class WeightPartitionTests(unittest.TestCase):
    def test_budget_selects_minimum_cpu_features(self):
        up = np.empty((256, 1024), dtype=np.float32)
        down = np.empty((1024, 256), dtype=np.float32)
        mib = 1024**2
        for budget, expected in (
            (3 * mib, 0),
            (2 * mib, 0),
            (3 * mib // 2, 256),
            (3 * mib // 2 - 1, 257),
            (0, 1024),
        ):
            with self.subTest(budget=budget):
                count = cpu_features_for_budget(up, down, budget)
                self.assertEqual(count, expected)
                _, (gpu_up, gpu_down) = split_mlp_weights(up, down, count)
                self.assertLessEqual(gpu_up.nbytes + gpu_down.nbytes, budget)

    def test_budget_uses_both_weight_element_sizes(self):
        up = np.empty((2, 3), dtype=np.float16)
        down = np.empty((3, 2), dtype=np.float32)
        self.assertEqual(cpu_features_for_budget(up, down, np.int64(24)), 1)

    def test_budget_rejects_invalid_inputs(self):
        up = np.empty((2, 3))
        down = np.empty((3, 2))
        with self.assertRaises(ValueError):
            cpu_features_for_budget(up, down, -1)
        with self.assertRaises(ValueError):
            cpu_features_for_budget(up, down.T, 0)
        for budget in (True, 1.5):
            with self.subTest(budget=budget), self.assertRaises(TypeError):
                cpu_features_for_budget(up, down, budget)

    def test_invalid_shapes_and_split_boundaries(self):
        up = np.zeros((5, 2))
        down = np.zeros((2, 5))
        for count in (-1, 3):
            with self.subTest(count=count), self.assertRaises(ValueError):
                split_mlp_weights(up, down, count)
        for count in (True, 1.5):
            with self.subTest(count=count), self.assertRaises(TypeError):
                split_mlp_weights(up, down, count)
        for invalid in (up.ravel(), up[:, :1], up[:4]):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                split_mlp_weights(invalid, down, 1)

    def test_partial_outputs_reconstruct_mlp(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((3, 2), dtype=np.float32)
        up = rng.standard_normal((2, 5), dtype=np.float32)
        down = rng.standard_normal((5, 2), dtype=np.float32)
        expected = np.maximum(x @ up, 0) @ down

        for count in (0, 2, 5):
            with self.subTest(cpu_features=count):
                cpu, gpu = split_mlp_weights(up, down, count)
                cpu_up, cpu_down = cpu
                gpu_up, gpu_down = gpu
                self.assertEqual(cpu_up.shape, (2, count))
                self.assertEqual(cpu_down.shape, (count, 2))
                np.testing.assert_array_equal(np.concatenate((cpu_up, gpu_up), axis=1), up)
                np.testing.assert_array_equal(np.concatenate((cpu_down, gpu_down)), down)
                cpu_output = np.maximum(x @ cpu_up, 0) @ cpu_down
                gpu_output = np.maximum(x @ gpu_up, 0) @ gpu_down
                np.testing.assert_allclose(cpu_output + gpu_output, expected, atol=1e-6)
