import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.matmul_probe import make_fixture
from src.runtime.execute import prepare_runner

class RunnerTests(unittest.TestCase):
    def test_mismatched_shapes_fail_before_device_preparation(self):
        x, _ = make_fixture(5, 3, 7)
        _, w = make_fixture(5, 4, 7)
        with patch("src.runtime.execute.prepare_device_matmul") as prepare:
            with self.assertRaises(ValueError):
                prepare_runner(x, w, 0.5)
            prepare.assert_not_called()

    def test_assembly_and_graph_reuse(self):
        def prepare(device, rows, weights, *, stage_inputs=False):
            self.assertFalse(stage_inputs)
            self.assertGreater(len(rows), 0)
            return lambda: rows @ weights

        for shape in ((5, 3, 7), (7, 4, 2)):
            x, w = make_fixture(*shape)
            reference = x @ w
            for fraction, devices in (
                (0.0, {"gpu"}),
                (0.5, {"cpu", "gpu"}),
                (1.0, {"cpu"}),
            ):
                for concurrent in (False, True):
                    with self.subTest(shape=shape, fraction=fraction, concurrent=concurrent):
                        with patch("src.runtime.execute.prepare_device_matmul", side_effect=prepare) as mock:
                            run = prepare_runner(x, w, fraction, concurrent=concurrent)
                            self.assertCountEqual(
                                [call.args[0] for call in mock.call_args_list], devices
                            )
                            for _ in range(2):
                                output = run()
                                self.assertEqual(output.shape, reference.shape)
                                self.assertEqual(output.dtype, reference.dtype)
                                np.testing.assert_allclose(output, reference, rtol=1e-4, atol=2e-4)
                            self.assertEqual(mock.call_count, len(devices))


if __name__ == "__main__":
    unittest.main()
