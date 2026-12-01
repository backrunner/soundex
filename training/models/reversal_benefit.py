"""P100 counterfactual benefit of a one-sided reversal of P97's actual proposal."""

import torch
from torch import nn

from models.shared_support_probe import amplitude_from_db, coordinates, eligibility

BASE = 15
INSTANT = 27
FULL = 39


def lower_partials(db, offset):
    """Interpolated dB at f/4, f/5, f/6 and contrast with the two adjacent bins."""
    bins = torch.arange(129, device=db.device, dtype=db.dtype)
    divisors = db.new_tensor((4, 5, 6))
    locations = bins[:, None, None] / divisors[:, None] + offset + db.new_tensor((-1, 0, 1))
    locations = locations.clamp(0, 128)
    lower = locations.long()
    alpha = locations - lower
    lo = db[..., lower]
    samples = lo + alpha * (db[..., (lower + 1).clamp_max(128)] - lo)
    center = samples[..., 1]
    contrast = center - (samples[..., 0] + samples[..., 2]) * 0.5
    return torch.cat((center, contrast), -1) / 20


def predictors(x, observed, hf, follow, reverse, bands, motion):
    """Q scales physical error to local amplitude. S converts score back to squared error."""
    q = (observed + follow.abs() + hf).clamp_min(1e-30)
    axis = follow.sign()[..., None]
    local = torch.cat(
        (
            x,
            axis,
            (follow / q)[..., None],
            ((reverse.abs() - follow.abs()) / q)[..., None],
            axis * x[..., 4:8],
        ),
        -1,
    )
    design = torch.cat((local, bands, axis * bands, motion, axis * motion), -1)
    return design, (follow - reverse).abs() * q


def counterfactual(follow, reverse, reference_change):
    return (follow - reverse) * (follow + reverse - 2 * reference_change)


class BenefitHead(nn.Module):
    """One native hop downstream of the frozen P97 graph. Ties follow P97 exactly."""

    def __init__(self, coefficients, arm):
        super().__init__()
        if arm not in ("current", "instant", "offset", "harmonic", "repeated"):
            raise ValueError("unknown benefit head")
        self.arm = arm
        self.register_buffer("coefficients", torch.as_tensor(coefficients, dtype=torch.float64))

    def forward(self, features, condition, proposal, memory):
        cur = features[:, 0]
        captured = cur[:, 0]
        next_memory = torch.cat((captured, torch.ones_like(captured[:, :1])), -1)
        x = coordinates(cur, condition).double()
        a = amplitude_from_db(cur.double())
        f = amplitude_from_db(proposal[:, 0].double()) - a
        v = torch.minimum(torch.maximum(-f, 1e-10 - a), 1e5 - a)
        hf = (torch.pow(10.0, x[..., 6] + x[..., 7]) - 1e-10).clamp_min(0)
        offset = 2 if self.arm == "offset" else 0
        bands = lower_partials(cur, offset)
        previous = torch.where(memory[:, -1:, None] > 0, memory[:, None, :129], cur)
        motion = (
            bands - lower_partials(previous, offset)
            if self.arm in ("harmonic", "offset")
            else torch.zeros_like(bands)
        )
        design, scale = predictors(x, a, hf, f, v, bands.double(), motion.double())
        score = (design * self.coefficients).sum(-1)
        switch = eligibility(condition) & (scale > 0) & (score > 0)
        # Form the physical alternative directly to avoid precision loss near the floor.
        reverse_db = 20 * torch.log10(
            (2 * a - amplitude_from_db(proposal[:, 0].double())).clamp(1e-10, 1e5)
        )
        out = torch.where(switch, reverse_db.to(cur.dtype), proposal[:, 0])
        return torch.stack((out, proposal[:, 1]), 1), next_memory
