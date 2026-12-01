"""Signed HF changes on the Rust crossover's magnitude frame grid (FFT 256, hop 128)."""

import math

import torch

from models.fused_spectrum import BURN

ARMS = ("whole_scalar", "editable_scalar", "whole_bins", "editable_bins")


def calibrated_magnitude(db):
    values = db.double()
    # sqrt(1 or 2 / (N * sum(periodic Hann**2))) is per-bin PCM RMS.
    scale = values.new_full((129,), math.sqrt(2 / (256 * 96)))
    scale[0] = scale[-1] = math.sqrt(1 / (256 * 96))
    return torch.pow(10, values.clamp(-200, 100) / 20) * scale


def change_risk(actual, original, weights, rates, arm):
    if arm not in ARMS or actual.ndim != 3 or actual.size(-1) != 129 or actual.size(1) < 2:
        raise ValueError("unknown objective or incomplete native grid")
    if (
        actual.shape != original.shape
        or actual.shape != weights.shape
        or rates.numel() != len(actual)
    ):
        raise ValueError("unequal native frame or sample-rate coverage")
    high = (torch.arange(129, device=actual.device) * rates.reshape(-1, 1) >= 8000 * 256)[:, None]
    support = high
    if arm.startswith("editable"):
        support = high * torch.minimum(weights[:, 1:], weights[:, :-1]).detach()
    target = original.detach()
    if arm.endswith("bins"):
        err = (actual.diff(dim=1) - target.diff(dim=1)) * support
    else:

        def level_delta(z):
            return torch.linalg.vector_norm(z[:, 1:] * support, dim=-1) - torch.linalg.vector_norm(
                z[:, :-1] * support, dim=-1
            )

        err = level_delta(actual) - level_delta(target)
    return torch.linalg.vector_norm(err.flatten(1), dim=1) / math.sqrt(err.size(1))


def fusion_inputs(prediction, features, truth, weights):
    dry = calibrated_magnitude(features[:, 0, BURN:-1]).detach()
    predicted = calibrated_magnitude(prediction[:, 0, BURN:-1])
    return dry + (predicted - dry) * weights.detach(), calibrated_magnitude(truth).detach()
