"""P92 signed HF envelope-change risk on aligned original-reference PCM."""

from math import sqrt

import torch

from evaluation.restoration_panel import SIZES
from models.multires_spectrum import ABSOLUTE_POWER_FLOOR, FFT_SIZES, RELATIVE_POWER_FLOOR
from models.raw_hf_shape import _magnitude

# 'fused' names the exact P91 short-window normalized training control.
ARMS = {
    "fused": (FFT_SIZES, True),
    "long_normalized": (SIZES, True),
    "short_absolute": (FFT_SIZES, False),
    "long_absolute": (SIZES, False),
}


def window_level_risk(wave, reference, rates, arm):
    sizes, normalized = ARMS[arm]
    rates = rates.reshape(-1)
    if (
        wave.ndim != 2
        or wave.shape != reference.shape
        or wave.shape[0] != len(rates)
        or wave.shape[1] < max(sizes) * 5 // 4
        or not torch.all((rates == 44100) | (rates == 48000))
    ):
        raise ValueError("aligned PCM at supported rates and two full windows required")
    values = []
    for size in sizes:
        window = torch.hann_window(size, dtype=wave.dtype, device=wave.device)
        sides = wave.new_full((size // 2 + 1,), 2)
        sides[0] = sides[-1] = 1
        scale = (sides / (size * window.square().sum())).sqrt()
        high = (torch.arange(len(sides), device=wave.device) * rates[:, None] >= 8000 * size)[
            :, None
        ]
        ref = _magnitude(reference.detach(), window, scale)
        target = torch.linalg.vector_norm(ref * high, dim=-1)
        predicted = torch.linalg.vector_norm(_magnitude(wave, window, scale) * high, dim=-1)
        change = (predicted - target).diff(dim=1)
        if normalized:
            denom = (
                target.square().mean(1)
                + RELATIVE_POWER_FLOOR * ref.square().sum(-1).mean(-1)
                + ABSOLUTE_POWER_FLOOR
            )
            risk = (change.square().mean(1) / denom + 1e-6).sqrt() - 1e-3
        else:
            # vector_norm has a finite zero subgradient at exact equality.
            risk = torch.linalg.vector_norm(change, dim=1) / sqrt(change.shape[1])
        values.append(risk)
    return torch.stack(values).mean(0)
