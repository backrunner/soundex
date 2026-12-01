"""P99 one-hop direction estimator at a common physical magnitude budget."""

import numpy as np
import torch
from torch import nn

from models.shared_support_probe import DIM, amplitude_from_db, coordinates, eligibility
from models.signed_correction import basis_amplitudes


def direction_features(current, previous, condition):
    x = coordinates(current, condition)
    past = coordinates(previous, condition)
    return torch.cat((x, x[..., 4:] - past[..., 4:]), -1)


def grid_amount(x, residual, budget):
    scale, observed, cal = basis_amplitudes(x)
    proposed = (x @ budget[:DIM]) * residual + (x @ budget[DIM:]) * scale
    room = np.maximum(0, np.minimum(observed - 1e-10 * cal, 1e5 * cal - observed))
    return np.minimum(abs(proposed), room)


def direction_db(current, previous, parent, cond, budget, coef):
    # A reversed correction may almost cancel the entire observed amplitude.
    # Carry both terms through the final log in double, then return the native dtype.
    x = direction_features(current.double(), previous.double(), cond.double())
    a, b = amplitude_from_db(current.double()), amplitude_from_db(parent.double())
    d = b - a
    scale = (torch.pow(10.0, x[..., 6] + x[..., 7]) - 1e-10).clamp_min(0)
    proposed = (x[..., :DIM] * budget[:DIM]).sum(-1) * d + (x[..., :DIM] * budget[DIM:]).sum(
        -1
    ) * scale
    amount = torch.minimum(proposed.abs(), torch.minimum(a - 1e-10, 1e5 - a).clamp_min(0))
    reverse = (x * coef).sum(-1) < 0
    signed = torch.where(reverse ^ (d < 0), -amount, amount)
    db = torch.where(amount == 0, current, 20 * torch.log10((a + signed).clamp(1e-10, 1e5)))
    return torch.where(eligibility(cond), db.to(current.dtype), parent)


class HistoryDirection(nn.Module):
    """Single deployment hop. Each row owns the preceding physical-channel spectrum."""

    def __init__(self, parent, budget, coef, *, real_history):
        super().__init__()
        self.parent = parent
        self.parent_size = parent.state_size
        self.real_history = real_history
        self.register_buffer("budget", torch.as_tensor(budget, dtype=torch.float32))
        self.register_buffer("coef", torch.as_tensor(coef, dtype=torch.float32))

    def forward(self, features, context, condition, state):
        pred, next_parent = self.parent(features, context, condition, state[:, : self.parent_size])
        current = features[:, 0]
        previous = current
        if self.real_history:
            saved = state[:, self.parent_size : -1].unsqueeze(1)
            previous = torch.where(state[:, -1:].unsqueeze(1) > 0, saved, current)
        mag = direction_db(current, previous, pred[:, 0], condition, self.budget, self.coef)
        next_state = torch.cat((next_parent, current[:, 0], torch.ones_like(current[:, 0, :1])), -1)
        return torch.stack((mag, pred[:, 1]), 1), next_state.reshape(-1, self.parent_size + 130)
