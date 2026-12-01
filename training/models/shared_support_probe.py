"""P97 input-conditioned interpolation of a frozen model's HF magnitude correction."""

import numpy as np
import torch

# Intercept, frequency, cutoff and rate form the geometry control.
GEOMETRY = 4
DIM = 8


def coordinates(db, condition):
    """Causal current-hop quantities. The counterpart and original are unavailable here."""
    base = torch.ones_like(db)
    frequency = torch.arange(129, device=db.device, dtype=db.dtype) / 128
    cutoff = condition[..., 1:2]
    rate = condition[..., :1]
    amplitude = amplitude_from_db(db)
    rms = amplitude.square().mean(-1, keepdim=True).clamp_min(1e-20).sqrt()
    level = 20 * torch.log10(rms)
    left = torch.cat((db[..., :1], db[..., :-1]), -1)
    right = torch.cat((db[..., 1:], db[..., -1:]), -1)
    high = (frequency * rate * 24000 >= 8000).expand_as(db)
    hf_level = 10 * torch.log10(
        ((amplitude.square() * high).sum(-1, keepdim=True) / high.sum(-1, keepdim=True)).clamp_min(
            1e-20
        )
    )
    return torch.stack(
        (
            base,
            base * frequency,
            base * cutoff,
            base * rate,
            (db - level) / 20,
            (db - (left + right) * 0.5) / 20,
            base * level / 20,
            base * (hf_level - level) / 20,
        ),
        -1,
    )


def amplitude_from_db(db):
    return torch.pow(10.0, db.clamp(-200, 100) / 20)


def eligibility(condition):
    rate = torch.round(condition[..., :1] * 48000)
    freq = torch.arange(129, device=rate.device) * rate / 256
    cutoff = condition[..., 1:2] * (rate / 2)
    start = (cutoff - 500).clamp_min(0)
    pos = ((freq - start) / (cutoff + 500 - start).clamp_min(1)).clamp(0, 1)
    weight = 0.5 * (1 - torch.cos(torch.pi * pos))
    return (freq >= 8000) & (weight < 1) & (condition[..., 2:3] > 0)


def routed_db(observed, parent, condition, coefficients):
    gate = (coordinates(observed, condition) * coefficients).sum(-1).clamp(0, 1)
    a, b = amplitude_from_db(observed), amplitude_from_db(parent)
    mixed = 20 * torch.log10(((1 - gate) * a + gate * b).clamp_min(1e-10))
    mixed = torch.where(gate == 0, observed, torch.where(gate == 1, parent, mixed))
    return torch.where(eligibility(condition), mixed, parent)


class RoutedModel(torch.nn.Module):
    def __init__(self, model, coefficients):
        super().__init__()
        self.base = model
        self.register_buffer("coefficients", torch.as_tensor(coefficients, dtype=torch.float32))

    def forward(self, features, context, condition, state):
        prediction, state = self.base(features, context, condition, state)
        magnitude = routed_db(features[:, 0], prediction[:, 0], condition, self.coefficients)
        return torch.stack((magnitude, prediction[:, 1]), 1), state


def solve(moments, target, size):
    """RMS-standardized ridge on physical residuals with a fixed penalty on slopes."""
    a = moments[:size, :size]
    b = target[:size]
    if a[0, 0] <= 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("no finite frozen-model correction power")
    s = np.sqrt(np.maximum(np.diag(a), a[0, 0] * 1e-12))
    penalty = np.eye(size) * 1e-6
    penalty[0, 0] = 0
    coef = np.linalg.solve(a / np.outer(s, s) + penalty, b / s) / s
    return np.pad(coef, (0, max(DIM - size, 0))).astype(np.float32)
