"""Check unprofiled routing and parity with the original benchmark grid."""

import argparse
import csv
import io
import unittest
from unittest.mock import patch

import demo
from benchmarks import run_selected
from src.scheduler.dataset import candidate_features
from src.scheduler.router import candidates, rank


class DemoCheck(unittest.TestCase):
    def test_unseen_live_dispatch_without_profiles(self):
        with patch("sys.argv", ["demo.py", "--shape", "6x384x512x2048", "--online"]), \
             patch("demo.evaluate", side_effect=AssertionError("profile lookup")), \
             patch("demo.subprocess.run") as run, patch("builtins.print"):
            demo.main()
        self.assertEqual(run.call_args.args[0][-8:],
                         ["6", "384", "512", "2048", "--seed", "0", "--fraction", "0.25"])

    def test_known_predictions(self):
        score, selected = rank((1, 96, 256, 1024))[0]
        self.assertAlmostEqual(score, 1.068, places=3)
        self.assertEqual(selected["mode"], "gpu_only")
        self.assertEqual(rank((16, 192, 256, 1024))[0][1]["cpu_rows"], 1920)

    def test_budget(self):
        shape = (1, 96, 256, 1024)
        ranked = rank(shape, 1048576)
        self.assertEqual(len(ranked), 5)
        self.assertEqual(ranked[0][1]["cpu_mlp_features"], 512)
        self.assertTrue(all(row["gpu_mlp_weight_bytes"] <= 1048576 for _, row in ranked))
        self.assertEqual(rank(shape, 0)[0][1]["cpu_mlp_features"], 1024)

    def test_small_and_uneven_dimensions(self):
        self.assertEqual(len(list(candidates((1, 1, 3, 1)))), 2)
        rows = list(candidates((1, 3, 7, 11)))
        self.assertEqual(len(rows), len({tuple(candidate_features(row)) for row in rows}))
        for row in rows:
            if row["mode"] == "weight_budget":
                self.assertEqual(row["gpu_mlp_weight_bytes"], 56 * (11-row["cpu_mlp_features"]))
            else:
                self.assertEqual(int(row["cpu_fraction"] * 3), row["cpu_rows"])

    def test_invalid_shapes(self):
        for value in ("1x2", "1x0x2x4", "-1x2x3x4", "1x2x3xz"):
            with self.assertRaises(argparse.ArgumentTypeError):
                demo.parse_shape(value)

    def test_profile_parity(self):
        profiles = demo.ROOT / "results/raw/scheduler"
        paths = list(profiles.glob("*/*/summary.csv"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path), path.open() as file:
                measured = list(csv.DictReader(file))
                generated = list(candidates(demo.parse_shape(path.parent.name)))
                def signature(row):
                    return tuple(candidate_features(row)), int(row["gpu_mlp_weight_bytes"])
                self.assertCountEqual(map(signature, generated), map(signature, measured))

    def test_offline_test_comparison(self):
        with patch("sys.argv", ["demo.py", "--offline"]), \
             patch("demo.subprocess.run") as run, \
             patch("sys.stdout", new_callable=io.StringIO) as output:
            demo.main()
        run.assert_not_called()
        self.assertIn("Router accuracy", output.getvalue())
        self.assertIn("Always-GPU regret", output.getvalue())
        self.assertIn("Prediction MAE", output.getvalue())
        for path in (demo.ROOT / "results/raw/scheduler/test").glob("*/summary.csv"):
            self.assertIn(path.parent.name, output.getvalue())

    def test_online_budget(self):
        with patch("sys.argv", ["demo.py", "--online", "--shape", "3x80x256x1024",
                                "--budget-mb", "1"]), patch("demo.subprocess.run") as run, \
             patch("sys.stdout", new_callable=io.StringIO) as output:
            demo.main()
        self.assertEqual(run.call_args.args[0][-2:], ["--budget", "786432"])
        self.assertIn("640 features", output.getvalue())

    def test_mode_validation(self):
        for args in ([], ["--offline", "--online"], ["--online"],
                     ["--offline", "--budget-mb", "1"],
                     ["--online", "--shape", "1x2x3x4", "--budget-mb", "-1"]):
            with patch("sys.argv", ["demo.py", *args]), patch("sys.stderr"), \
                 self.assertRaises(SystemExit) as error:
                demo.main()
            self.assertEqual(error.exception.code, 2)

    def test_warmed_timing(self):
        argv = ["run_selected", "1", "2", "4", "8", "--seed", "0", "--fraction", "0"]
        x, weights = run_selected.make_block_fixture(1, 2, 4, 8, seed=0)
        expected = run_selected.reference_block(x, weights).output
        with patch("sys.argv", argv), patch.object(run_selected, "prepare_block_runner") as prepare, \
             patch.object(run_selected, "perf_counter", side_effect=range(62)), \
             patch("sys.stdout", new_callable=io.StringIO) as output:
            prepare.return_value.return_value = expected
            run_selected.main()
        self.assertEqual(prepare.return_value.call_count, 35)
        self.assertIn("1000.000 ms (30 calls)", output.getvalue())

    def test_new_test_shapes_match_offline_and_online_routing(self):
        # Larger held-out workloads include both GPU and row-split decisions.
        from src.scheduler.model import predict_ms
        from src.scheduler.router import CHECKPOINT
        from src.scheduler.training_data import load_tensors
        import torch

        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        directory = demo.ROOT / "results/raw/scheduler/test"
        for path in directory.glob("*/summary.csv"):
            with self.subTest(workload=path.parent.name):
                x, _ = load_tensors(path)
                scores = predict_ms(checkpoint, x)
                _, selected = rank(demo.parse_shape(path.parent.name))[0]
                self.assertEqual(len(scores), 16)
                torch.testing.assert_close(x[scores.argmin()],
                                           torch.tensor(candidate_features(selected), dtype=x.dtype))
