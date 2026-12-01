"""Paired raw-OLA HF magnitude distribution supervision for P88."""

import torch

from models.multires_spectrum import ABSOLUTE_POWER_FLOOR, FFT_SIZES, RELATIVE_POWER_FLOOR


def _magnitude(pcm, window, scale):
    size = len(window)
    frames = pcm.unfold(-1, size, size // 4) * window
    return torch.fft.rfft(frames).abs() * scale


def hf_shape_risk(wave, reference, rates):
    """Per-example reference-energy-weighted squared chord distance above 8 kHz.

    An extra common floor coordinate gives a defined direction for missing HF.
    Only reference HF energy weights frames. Silent targets have zero auxiliary
    weight and remain supervised by the original direct, raw and fused losses.
    """
    return _shape_risks(wave, reference, rates, temporal=False)[0]


def hf_shape_risks(wave, reference, rates):
    """Static and adjacent-frame HF risks on the same supervised PCM.

    Compare signed half-displacements of augmented unit vectors. Weight each
    adjacent pair by its mean reference HF power, retaining onsets and offsets.
    """
    return _shape_risks(wave, reference, rates, temporal=True)


def _shape_risks(wave, reference, rates, *, temporal):
    rates = rates.reshape(-1)
    if (
        wave.ndim != 2
        or wave.shape != reference.shape
        or len(rates) != len(wave)
        or wave.shape[-1] < max(FFT_SIZES) + (max(FFT_SIZES) // 4 if temporal else 0)
        or not torch.all((rates == 44100) | (rates == 48000))
    ):
        raise ValueError("aligned complete PCM windows and physical sample rates required")
    target = reference.detach()
    result = wave.new_zeros(len(wave))
    change = wave.new_zeros(len(wave))
    for size in FFT_SIZES:
        window = torch.hann_window(size, dtype=wave.dtype, device=wave.device)
        sides = wave.new_full((size // 2 + 1,), 2)
        sides[0] = sides[-1] = 1
        scale = (sides / (size * window.square().sum())).sqrt()
        high = (torch.arange(len(sides), device=wave.device) * rates[:, None] >= 8000 * size)[
            :, None, :
        ]

        b = _magnitude(target, window, scale)
        floor = (
            b.square().sum(-1).mean(-1, keepdim=True) * RELATIVE_POWER_FLOOR + ABSOLUTE_POWER_FLOOR
        )
        a, b = _magnitude(wave, window, scale) * high, b * high
        power = b.square().sum(-1)
        norm_a = (a.square().sum(-1) + floor).sqrt()
        norm_b = (power + floor).sqrt()
        difference = a / norm_a[..., None] - b / norm_b[..., None]
        floor_difference = floor.sqrt() / norm_a - floor.sqrt() / norm_b
        chord = 0.5 * (difference.square().sum(-1) + floor_difference.square())
        result = result + (power * chord).mean(-1) / (power.mean(-1) + floor[:, 0])
        if temporal:
            displacement = 0.125 * (
                difference.diff(dim=1).square().sum(-1) + floor_difference.diff(dim=1).square()
            )
            weight = (power[:, 1:] + power[:, :-1]) * 0.5
            change = change + (weight * displacement).mean(-1) / (weight.mean(-1) + floor[:, 0])
    return result / len(FFT_SIZES), change / len(FFT_SIZES)
