import unittest

from src.runtime.partition import partition_rows


class PartitionTests(unittest.TestCase):
    def test_ranges_cover_each_row_once(self):
        for m, fraction, cpu_rows in (
            (5, 0.0, 0),
            (5, 1.0, 5),
            (5, 0.5, 2),
            (7, 0.25, 1),
            (1, 0.5, 0),
        ):
            with self.subTest(m=m, fraction=fraction):
                cpu, gpu = partition_rows(m, fraction)
                self.assertEqual(cpu, range(cpu_rows))
                self.assertEqual(gpu, range(cpu_rows, m))

    def test_invalid_inputs(self):
        for m, fraction in ((0, 0.5), (5, -0.1), (5, 1.1), (5, float("nan"))):
            with self.subTest(m=m, fraction=fraction):
                with self.assertRaises(ValueError):
                    partition_rows(m, fraction)


if __name__ == "__main__":
    unittest.main()
