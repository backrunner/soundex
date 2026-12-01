"""Causal per-frequency prediction of the conditional original magnitude residual."""

import torch
from torch import nn

from models.shared_support_probe import amplitude_from_db, coordinates, eligibility

WIDTH = 17
ARMS = ("two", "three", "same_mask", "repeated")


def predictors(observed, proposal, previous, condition):
    db, phase = observed.unbind(-3)
    pred, pred_phase = proposal.unbind(-3)
    x = coordinates(db, condition)
    a, p = amplitude_from_db(db.double()), amplitude_from_db(pred.double())
    follow = p - a
    reverse = (2 * a - p).clamp(1e-10, 1e5) - a
    hf = (10.0 ** (x[..., 6].double() + x[..., 7].double()) - 1e-10).clamp_min(0)
    scale = (a + follow.abs() + hf).clamp_min(1e-10)
    left = torch.cat((db[..., :1], db[..., :-1]), -1)
    right = torch.cat((db[..., 1:], db[..., -1:]), -1)
    motion = (db - previous) / 20
    motion_left = torch.cat((motion[..., :1], motion[..., :-1]), -1)
    motion_right = torch.cat((motion[..., 1:], motion[..., -1:]), -1)
    local = torch.stack(
        (
            (db - left) / 20,
            (db - right) / 20,
            motion,
            motion_left,
            motion_right,
            (pred - db) / 20,
            (follow / scale).float(),
            (reverse / scale).float(),
            (pred_phase - phase).cos(),
            (pred_phase - phase).sin(),
        ),
        -1,
    )
    return torch.cat((x[..., 1:], local), -1), follow, reverse, scale


def action_indices(estimate, follow, reverse, arm):
    if arm not in ARMS:
        raise ValueError("unknown action family")
    take_observed = estimate.abs() < (estimate - follow).abs()
    chosen = take_observed.long()
    if arm != "two":
        current = torch.where(take_observed, torch.zeros_like(follow), follow)
        chosen = torch.where((estimate - reverse).abs() < (estimate - current).abs(), 2, chosen)
    return chosen


class BinActionHead(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("unknown action family")
        self.arm = arm
        self.regressor = nn.Sequential(
            nn.Linear(WIDTH, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        self.register_buffer("center", torch.zeros(WIDTH))
        self.register_buffer("spread", torch.ones(WIDTH))

    def estimate(self, x):
        return self.regressor((x - self.center) / self.spread).squeeze(-1)

    def select(self, features, condition, proposal, memory):
        db = features[:, 0]
        previous = torch.where(memory[:, -1:, None] > 0, memory[:, None, :129], db)
        if self.arm == "repeated":
            previous = db
        x, f, v, q = predictors(features, proposal, previous, condition)
        action = action_indices(self.estimate(x).double(), f / q, v / q, self.arm)
        return torch.where(eligibility(condition), action, 0)

    def forward(self, features, condition, proposal, memory):
        db = features[:, 0]
        action = self.select(features, condition, proposal, memory)
        a = amplitude_from_db(db.double())
        p = amplitude_from_db(proposal[:, 0].double())
        reflected = (20 * torch.log10((2 * a - p).clamp(1e-10, 1e5))).to(db.dtype)
        alternate = db if self.arm == "same_mask" else reflected
        mag = torch.where(action == 2, alternate, torch.where(action == 1, db, proposal[:, 0]))
        next_memory = torch.cat((db[:, 0], torch.ones_like(db[:, 0, :1])), -1)
        return torch.stack((mag, proposal[:, 1]), 1), next_memory
