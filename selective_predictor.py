"""Reusable selective prediction wrapper for any PyTorch image classifier.

Fits post-hoc temperature scaling and an empirical clean-validation confidence
cutoff so downstream applications can abstain ("unsure") instead of forcing
low-confidence predictions under distribution shift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class SelectivePredictionResult:
    """Per-sample selective prediction outputs."""

    predicted_labels: np.ndarray
    top_scores: np.ndarray
    entropies: np.ndarray
    answered: np.ndarray


class SelectiveClassifier:
    """Wrap any PyTorch logit classifier with calibration and abstain logic."""

    def __init__(
        self,
        model: nn.Module,
        target_coverage: float = 0.90,
        mc_passes: int = 1,
        device: torch.device | str = "cpu",
    ) -> None:
        if not 0.0 < target_coverage <= 1.0:
            raise ValueError("target_coverage must be in (0, 1].")
        if mc_passes < 1:
            raise ValueError("mc_passes must be >= 1.")

        self.model = model
        self.target_coverage = target_coverage
        self.mc_passes = mc_passes
        self.device = torch.device(device)
        self.temperature: float = 1.0
        self.cutoff: float | None = None

    def _collect_logits_and_labels(
        self, loader: Iterable[tuple[torch.Tensor, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        logits_all, labels_all = [], []
        with torch.no_grad():
            for xb, yb in loader:
                logits_all.append(self.model(xb.to(self.device)).cpu())
                labels_all.append(yb.cpu())
        return torch.cat(logits_all, dim=0), torch.cat(labels_all, dim=0)

    def predict_probs(self, xb: torch.Tensor) -> torch.Tensor:
        """Compute calibrated softmax (or MC-averaged softmax) probabilities."""
        self.model.eval()
        if self.mc_passes > 1:
            for module in self.model.modules():
                if isinstance(module, nn.Dropout):
                    module.train()

        xb_dev = xb.to(self.device)
        with torch.no_grad():
            probs_sum: torch.Tensor | None = None
            for _ in range(self.mc_passes):
                probs = F.softmax(self.model(xb_dev) / self.temperature, dim=1)
                probs_sum = probs if probs_sum is None else probs_sum + probs
        assert probs_sum is not None
        return (probs_sum / self.mc_passes).cpu()

    def fit_calibration_and_cutoff(
        self,
        val_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
        use_temperature_scaling: bool = True,
    ) -> tuple[float, float]:
        """Fit temperature (on validation NLL) and freeze the confidence cutoff."""
        val_logits, val_labels = self._collect_logits_and_labels(val_loader)

        if use_temperature_scaling:
            log_temp = nn.Parameter(torch.zeros(1))
            optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=60)
            criterion = nn.CrossEntropyLoss()

            def closure() -> torch.Tensor:
                optimizer.zero_grad()
                loss = criterion(val_logits / torch.exp(log_temp), val_labels)
                loss.backward()
                return loss

            optimizer.step(closure)
            self.temperature = float(torch.exp(log_temp).clamp(0.05, 10.0).item())
        else:
            self.temperature = 1.0

        val_probs_list = []
        for xb, _ in val_loader:
            val_probs_list.append(self.predict_probs(xb))
        val_probs = torch.cat(val_probs_list, dim=0)
        val_scores = val_probs.max(dim=1).values.numpy()

        abstain_percentile = (1.0 - self.target_coverage) * 100.0
        self.cutoff = float(np.percentile(val_scores, abstain_percentile))
        return self.temperature, self.cutoff

    def predict(self, xb: torch.Tensor) -> SelectivePredictionResult:
        """Return predictions, top scores, entropies, and boolean answer mask."""
        if self.cutoff is None:
            raise RuntimeError("Call fit_calibration_and_cutoff() before predict().")

        probs = self.predict_probs(xb)
        scores, preds = probs.max(dim=1)
        clipped = probs.clamp(min=1e-12)
        entropies = -(clipped * clipped.log()).sum(dim=1)

        scores_np = scores.numpy()
        return SelectivePredictionResult(
            predicted_labels=preds.numpy(),
            top_scores=scores_np,
            entropies=entropies.numpy(),
            answered=(scores_np >= self.cutoff),
        )
