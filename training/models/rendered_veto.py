"""P103 fitted veto at the exact reversal opportunities of a frozen P102 head."""

import numpy as np
import torch

from models.bin_action import WIDTH, BinActionHead, action_indices, predictors
from models.shared_support_probe import eligibility


class RenderedVeto(BinActionHead):
    def __init__(self, parent, fit, threshold):
        super().__init__("three")
        self.load_state_dict(parent.state_dict())
        for name in ("center", "scale", "coef"):
            self.register_buffer("veto_" + name, torch.tensor(fit[name], dtype=torch.float64))
        self.threshold = threshold

    def select(self, features, condition, proposal, memory):
        db = features[:, 0]
        previous = torch.where(memory[:, -1:, None] > 0, memory[:, None, :129], db)
        x, f, v, q = predictors(features, proposal, previous, condition)
        action = action_indices(self.estimate(x).double(), f / q, v / q, "three")
        score = ((x.double() - self.veto_center) / self.veto_scale * self.veto_coef[:-1]).sum(-1)
        permit = (
            score + self.veto_coef[-1] > self.threshold
            if self.threshold is not None
            else torch.zeros_like(action, dtype=torch.bool)
        )
        chosen = torch.where((action == 2) & ~permit, 1, action)
        return torch.where(eligibility(condition), chosen, 0)


def fit_ridge(x, y, weights):
    """Closed-form matched weighted ridge, intercept unpenalized, fit-only scales."""
    x, y, w = np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(weights, np.float64)
    if (
        x.shape != (len(y), WIDTH)
        or not (w > 0).all()
        or not all(np.isfinite(v).all() for v in (x, y, w))
    ):
        raise ValueError("invalid marginal training examples")
    w = w / w.sum()
    center = w @ x
    scale = np.sqrt(w @ ((x - center) ** 2)).clip(1e-6)
    design = np.column_stack(((x - center) / scale, np.ones(len(x))))
    target_scale = float(np.sqrt(w @ (y * y))) or 1.0
    ridge = np.diag([0.01] * WIDTH + [0.0])
    h = design.T @ (w[:, None] * design) + ridge
    rhs = design.T @ (w * y / target_scale)
    coef = np.linalg.solve(h, rhs)
    np.testing.assert_allclose(h @ coef, rhs, atol=1e-10)
    return dict(
        center=center.tolist(), scale=scale.tolist(), coef=coef.tolist(), target_scale=target_scale
    ), design @ coef
