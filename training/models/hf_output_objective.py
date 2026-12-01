"""Absolute HF magnitude and within-band shape movement on aligned output PCM."""

import math

import torch

from evaluation.restoration_panel import SIZES
from models.raw_hf_shape import _magnitude


def _shape_movement(magnitude):
    level = torch.linalg.vector_norm(magnitude, dim=-1, keepdim=True)
    unit = magnitude / torch.where(level > 0, level, torch.ones_like(level))
    return 0.5 * (level[:, 1:] + level[:, :-1]) * unit.diff(dim=1)


def hf_output_risks(wave, reference, rates):
    """Return panel magnitude RMS and the root of mean shape-change error power.

    Each entry compares one supervised physical channel with its original.
    Analysis consumes complete windows only. The square root leaves shape
    supervision in PCM units and vector_norm supplies a finite zero subgradient.
    """
    rates = rates.reshape(-1)
    if (
        wave.ndim != 2
        or wave.shape != reference.shape
        or wave.shape[0] != len(rates)
        or wave.shape[1] < 2 * max(SIZES)
        or not torch.all((rates == 44100) | (rates == 48000))
    ):
        raise ValueError("aligned PCM at supported rates and two long windows required")

    wave, reference = wave.double(), reference.detach().double()
    magnitude, movement = [], []
    for size in SIZES:
        window = torch.hann_window(size, dtype=wave.dtype, device=wave.device)
        bins = torch.arange(size // 2 + 1, device=wave.device)
        sides = wave.new_full(bins.shape, 2)
        sides[0] = sides[-1] = 1
        scale = (sides / (size * window.square().sum())).sqrt()
        high = (bins * rates[:, None] >= 8000 * size)[:, None]
        predicted = _magnitude(wave, window, scale) * high
        clean = _magnitude(reference, window, scale) * high
        error = predicted - clean
        delta = _shape_movement(predicted) - _shape_movement(clean)
        magnitude.append(
            torch.linalg.vector_norm(error.flatten(1), dim=1) / math.sqrt(error.size(1))
        )
        movement.append(
            torch.linalg.vector_norm(delta.flatten(1), dim=1) / math.sqrt(delta.size(1))
        )
    return torch.stack(magnitude).mean(0), torch.linalg.vector_norm(
        torch.stack(movement), dim=0
    ) / math.sqrt(len(SIZES))
