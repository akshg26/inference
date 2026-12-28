import csv
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks import scheduler_data as data


def fake_sweep(settings):
    b, t, h, e = settings.shape[0]
    cases = [("gpu_only", 0, 0)]
    cases.extend(("row_split", int(b*t*f), e) for f in settings.splits)
    cases.extend(("weight_budget", b*t, e-budget//(8*h))
                 for budget in settings.gpu_weight_budgets)
    samples, summaries = [], []
    for mode, rows, features in cases:
        base = dict(batch=b, sequence=t, hidden=h, expansion=e, seed=settings.seed,
                    mode=mode, cpu_rows=rows, cpu_mlp_features=features)
        summaries.append(dict(base, status="ok", warmup_runs=settings.warmup,
                              requested_samples=settings.repeat, p50_ms=1, p95_ms=1))
        samples.extend(dict(base, sample=i+1, latency_ms=1) for i in range(settings.repeat))
    return samples, summaries


class DataCheck(unittest.TestCase):
    def test_partitions(self):
        parts = [list(data.workloads(p)) for p in ("train", "validation", "test")]
        self.assertEqual([len(p) for p in parts], [25, 20, 20])
        self.assertEqual(len(set().union(*parts)), 65)

    @patch.object(data, "sweep", side_effect=fake_sweep)
    def test_resume(self, sweep):
        with TemporaryDirectory() as root, patch.object(
            sys, "argv", ["collector", "train", "--output", root, "--limit", "1"]
        ):
            self.assertEqual(data.main(), 0)
            sys.argv[-1] = "2"
            self.assertEqual(data.main(), 0)
            self.assertEqual(sweep.call_count, 2)
            train = Path(root) / "train"
            with (train / "summary.csv").open() as file:
                self.assertEqual(len(list(csv.DictReader(file))), 32)
            samples = train / "1x16x256x1024" / "samples.csv"
            lines = samples.read_text().splitlines(keepends=True)
            self.assertEqual(len(lines), 481)
            samples.write_text("".join(lines[:-1]))
            self.assertEqual(data.main(), 0)
            self.assertEqual(sweep.call_count, 3)
