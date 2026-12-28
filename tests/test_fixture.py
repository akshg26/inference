import unittest

import numpy as np

from benchmarks.matmul_probe import make_fixture


class FixtureTests(unittest.TestCase):
    def test_rectangular_float32_inputs(self):
        x, w = make_fixture(5, 3, 7)
        self.assertEqual(x.shape, (5, 3))
        self.assertEqual(w.shape, (3, 7))
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(w.dtype, np.float32)

    def test_repeatable_seed(self):
        first = make_fixture(5, 3, 7)
        second = make_fixture(5, 3, 7)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)


if __name__ == "__main__":
    unittest.main()
