"""Unit tests for the reusable SelectiveClassifier wrapper."""

import unittest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from selective_predictor import SelectiveClassifier


class _TinyLinearNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Dropout(0.1), nn.Linear(12, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TestSelectiveClassifier(unittest.TestCase):
    def test_fit_and_predict_respects_cutoff_and_mc_passes(self) -> None:
        torch.manual_seed(0)
        x_val = torch.randn(40, 3, 2, 2)
        y_val = torch.randint(0, 3, (40,))
        val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=16, shuffle=False)

        wrapper = SelectiveClassifier(_TinyLinearNet(), target_coverage=0.80, mc_passes=3)
        with self.assertRaises(RuntimeError):
            wrapper.predict(x_val[:4])

        temp, cutoff = wrapper.fit_calibration_and_cutoff(val_loader, use_temperature_scaling=True)
        self.assertGreater(temp, 0.0)
        self.assertTrue(0.0 < cutoff <= 1.0)

        res = wrapper.predict(x_val[:8])
        self.assertEqual(res.predicted_labels.shape, (8,))
        self.assertEqual(res.top_scores.shape, (8,))
        self.assertEqual(res.entropies.shape, (8,))
        self.assertTrue(((res.top_scores >= cutoff) == res.answered).all())


if __name__ == "__main__":
    unittest.main()
