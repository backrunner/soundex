"""Real-valued Conv1d / ConvTranspose1d STFT and WOLA utilities.

All DFT and synthesis kernels are constructed in FP64 before casting to FP32
and avoid complex tensor ops so the static graph runs identically across CPU,
CUDA, MPS, and XLA (TPU) backends.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

FREQ_BINS_256 = 129


def build_dft_kernels(
    n_fft: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build real `(stft_kernel, idft_kernel, winsq_kernel)` in FP64 then cast to FP32.

    Returns:
      - `stft_kernel`: `[2 * (n_fft // 2 + 1), 1, n_fft]` periodic-Hann analysis kernel
      - `idft_kernel`: `[2 * (n_fft // 2 + 1), 1, n_fft]` weighted-overlap-add synthesis kernel
      - `winsq_kernel`: `[1, 1, n_fft]` squared periodic-Hann window for WOLA normalization
    """
    freq_bins = n_fft // 2 + 1
    n = torch.arange(n_fft, dtype=torch.float64)
    k = torch.arange(freq_bins, dtype=torch.float64).unsqueeze(1)
    win = 0.5 * (1.0 - torch.cos(2.0 * math.pi * n / float(n_fft)))
    angles = 2.0 * math.pi * k * n.unsqueeze(0) / float(n_fft)
    cos_w = torch.cos(angles) * win.unsqueeze(0)
    sin_w = -torch.sin(angles) * win.unsqueeze(0)
    stft_k = torch.cat((cos_w, sin_w), dim=0).unsqueeze(1).float()

    sides = torch.full((freq_bins, 1), 2.0, dtype=torch.float64)
    sides[0] = 1.0
    sides[-1] = 1.0
    scale = sides / float(n_fft)
    idft_k = torch.cat((scale * cos_w, scale * sin_w), dim=0).unsqueeze(1).float()
    winsq_k = (win * win).view(1, 1, n_fft).float()
    return stft_k, idft_k, winsq_k


_STFT256_KERNEL_CPU, _IDFT256_KERNEL_CPU, _WINSQ256_KERNEL_CPU = build_dft_kernels(256)


def causal_stft_256(wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable causal STFT using periodic Hann `FFT 256 / hop 128` framing.

    Args:
      wave: `[N, L]` mono/flattened channel waveforms.

    Returns:
      `(features_db_phase [N, 2, T, 129], cartesian_spec [N, 2, T, 129])`.
    """
    _n_batch, length = wave.shape
    fft_size, hop = 256, 128
    pad_left = fft_size - hop
    rem = (-length) % hop
    padded = F.pad(wave.float(), (pad_left, rem))
    kernel = _STFT256_KERNEL_CPU.to(device=wave.device, dtype=torch.float32)
    ri = F.conv1d(padded.unsqueeze(1), kernel, stride=hop)
    re = ri[:, :FREQ_BINS_256, :].transpose(1, 2)
    im = ri[:, FREQ_BINS_256:, :].transpose(1, 2)
    power = re.square() + im.square()
    db = 10.0 * power.clamp_min(1e-20).log10()
    safe_re = torch.where(power > 1e-20, re, torch.ones_like(re) * 1e-10)
    safe_imag = torch.where(power > 1e-20, im, torch.zeros_like(im))
    phase = torch.atan2(safe_imag, safe_re)
    return torch.stack((db, phase), dim=1), torch.stack((re, im), dim=1)


def causal_wola_256(cartesian: torch.Tensor, length: int) -> torch.Tensor:
    """Differentiable Hann-squared WOLA synthesis matching `FFT 256 / hop 128`.

    Args:
      cartesian: `[N, 2, T, 129]` complex spectra in real/imag planes.
      length: target waveform sample count.

    Returns:
      Reconstructed waveforms `[N, length]`.
    """
    fft_size, hop = 256, 128
    n_batch, _, n_hops, _ = cartesian.shape
    cart_ch = (
        cartesian.float()
        .permute(0, 1, 3, 2)
        .reshape(n_batch, 2 * FREQ_BINS_256, n_hops)
    )
    idft_k = _IDFT256_KERNEL_CPU.to(device=cartesian.device, dtype=torch.float32)
    winsq_k = _WINSQ256_KERNEL_CPU.to(device=cartesian.device, dtype=torch.float32)
    folded = F.conv_transpose1d(cart_ch, idft_k, stride=hop).squeeze(1)
    ones = torch.ones((1, 1, n_hops), device=cartesian.device, dtype=torch.float32)
    norm = (
        F.conv_transpose1d(ones, winsq_k, stride=hop)
        .squeeze(0)
        .squeeze(0)
        .clamp_min(1e-6)
    )
    pcm = (folded / norm)[:, fft_size - hop : fft_size - hop + length]
    return pcm.to(cartesian.dtype)
