"""Signed HF envelope and bin-change risks on paired raw overlap-add PCM."""

import torch

from models.multires_spectrum import ABSOLUTE_POWER_FLOOR, FFT_SIZES, RELATIVE_POWER_FLOOR
from models.raw_hf_shape import _magnitude


def hf_change_risks(wave, reference, rates):
    """Per-example P32-style normalized RMS risks on exactly the same >=8 kHz bins.

    Level compares signed changes of the HF RMS norm. Bin compares the complete
    signed magnitude-change vectors. The detached original supplies a shared
    denominator, so loud/weak examples use the same convention in both arms.
    """
    rates = rates.reshape(-1)
    if (
        wave.ndim != 2
        or wave.shape != reference.shape
        or len(wave) != len(rates)
        or wave.shape[-1] < max(FFT_SIZES) * 5 // 4
        or not torch.all((rates == 44100) | (rates == 48000))
    ):
        raise ValueError("aligned PCM and two complete windows at each physical rate required")
    level, bins = [], []
    for size in FFT_SIZES:
        window = torch.hann_window(size, device=wave.device, dtype=wave.dtype)
        sides = wave.new_full((size // 2 + 1,), 2)
        sides[0] = sides[-1] = 1
        scale = (sides / (size * window.square().sum())).sqrt()
        high = (torch.arange(len(sides), device=wave.device) * rates[:, None] >= 8000 * size)[
            :, None
        ]
        ref = _magnitude(reference.detach(), window, scale)
        floor = ref.square().sum(-1).mean(-1) * RELATIVE_POWER_FLOOR + ABSOLUTE_POWER_FLOOR
        a, b = _magnitude(wave, window, scale) * high, ref * high
        denom = b.square().sum(-1).mean(-1) + floor
        envelope_error = torch.linalg.vector_norm(a, dim=-1) - torch.linalg.vector_norm(b, dim=-1)
        level_power = envelope_error.diff(dim=1).square().mean(-1)
        bin_power = (a - b).diff(dim=1).square().sum(-1).mean(-1)
        level.append((level_power / denom + 1e-6).sqrt() - 1e-3)
        bins.append((bin_power / denom + 1e-6).sqrt() - 1e-3)
    return torch.stack(level).mean(0), torch.stack(bins).mean(0)
