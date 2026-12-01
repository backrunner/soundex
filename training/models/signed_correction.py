"""P98 signed magnitude corrections on the P97 native high-frequency support."""

import math

import numpy as np
import torch

from models.shared_support_probe import (
    DIM,
    RoutedModel,
    amplitude_from_db,
    coordinates,
    eligibility,
)


def correction_db(observed, parent, condition, coefficients, *, bounded):
    x = coordinates(observed, condition)
    a, b = amplitude_from_db(observed), amplitude_from_db(parent)
    gain = (x * coefficients[:DIM]).sum(-1)
    additive = (x * coefficients[DIM:]).sum(-1)
    # Same current-hop HF RMS coordinate used by the fit. The frontend floor
    # has no additive authority on digital silence.
    scale = (torch.pow(10.0, x[..., 6] + x[..., 7]) - 1e-10).clamp_min(0.0)
    change = gain * (b - a) + additive * scale
    if bounded:
        change = torch.minimum(torch.maximum(change, (b - a).clamp_max(0)), (b - a).clamp_min(0))
    mag = (a + change).clamp(1e-10, 1e5)
    db = torch.where(
        change == 0, observed, torch.where(change == b - a, parent, 20 * torch.log10(mag))
    )
    return torch.where(eligibility(condition), db, parent)


class CorrectionModel(RoutedModel):
    def __init__(self, model, coef, *, bounded):
        super().__init__(model, coef)
        self.bounded = bounded

    def forward(self, features, context, condition, state):
        pred, state = self.base(features, context, condition, state)
        mag = correction_db(
            features[:, 0], pred[:, 0], condition, self.coefficients, bounded=self.bounded
        )
        return torch.stack((mag, pred[:, 1]), 1), state


def basis_amplitudes(x):
    """Recover calibrated amplitudes from P97's frozen, FP32 dB coordinates."""
    calibration = np.where(x[..., 1] == 1, 1.0, math.sqrt(2.0)) / math.sqrt(256 * 96)
    scale = np.maximum(10.0 ** (x[..., 6] + x[..., 7]) - 1e-10, 0) * calibration
    db = 20 * (x[..., 4].astype(np.float64) + x[..., 6])
    observed = 10.0 ** (np.clip(db, -200, 100) / 20) * calibration
    return scale, observed, calibration


def applied_change(x, residual, coef, *, bounded, swap=False):
    scale, observed, calibration = basis_amplitudes(x)
    predictors = x[::-1] if swap else x
    change = (predictors @ coef[:DIM]) * residual + (predictors @ coef[DIM:]) * scale
    if bounded:
        change = np.clip(change, np.minimum(0, residual), np.maximum(0, residual))
    return np.clip(change, 1e-10 * calibration - observed, 1e5 * calibration - observed)
