"""Run explicitly with ../../.venv/bin/python -m unittest tests.scheduler_model_check."""

import unittest

import torch

from src.scheduler.model import FEATURES, LatencyPredictor
from src.scheduler.train import train_step, validation_mse


class ModelCheck(unittest.TestCase):
    def test_negative_log_predictions_and_weighting(self):
        x = torch.tensor([[-1.0], [-2.0]])
        y = torch.tensor([[1.0], [1.0]])
        weights = torch.tensor([[4.0], [1.0]])
        model = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.ones_(model.weight)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        self.assertAlmostEqual(train_step(model, x, y, weights, optimizer), 1.6)
        self.assertAlmostEqual(validation_mse(model, x, y, torch.nn.MSELoss()), 2.5)
        self.assertAlmostEqual(validation_mse(model, x, x.exp(), torch.nn.MSELoss()), 0.0)

    def test_batch(self):
        model = LatencyPredictor()
        x = torch.linspace(-1, 1, 3 * len(FEATURES)).reshape(3, -1)
        y = model(x)
        self.assertEqual(y.shape, (3, 1))
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(y[:1], model(x[:1]))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 321)
        y.mean().backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
