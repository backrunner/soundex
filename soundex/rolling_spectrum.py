"""Trailing magnitude context using the existing 256-point analysis stream.

The small-window control uses the same projection, lag, and state size.
Only the analysis window changes. No additional input or future samples.
SPDX-License-Identifier: Apache-2.0
"""

import torch
from torch import nn
from torch.nn import functional as F

N = 2048
HOP = 128
BINS = N // 2 + 1
LAG = 4


class _Inverse(torch.autograd.Function):
    """Export the observation-only FFT pair as standard ONNX opset 17 DFT."""

    @staticmethod
    def forward(ctx, x):
        z = torch.fft.ifft(torch.complex(x[..., 0], x[..., 1]), n=256)
        return torch.stack([z.real, z.imag], -1)

    @staticmethod
    def symbolic(g, x):
        return g.op("DFT", x, axis_i=2, onesided_i=0, inverse_i=1)


class _Forward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        z = torch.fft.rfft(x[..., 0], n=N)
        return torch.stack([z.real, z.imag], -1)

    @staticmethod
    def symbolic(g, x):
        return g.op("DFT", x, axis_i=2, onesided_i=1, inverse_i=0)


def trailing(block, state, win):
    """Reconstruct windowed PCM from adjacent periodic-Hann analyses.

    The new hop is still Hann weighted. Use the bounded ratio of the two
    windows only at that edge. All older samples use the exact complementary
    sum. The carried prefix contains 14 complete hops and one pending half.
    """
    batch = block.shape[0]
    prev = state[:, : 14 * HOP]
    half = state[:, 14 * HOP : 15 * HOP]
    seen = torch.cat([half[:, None], block[:, :-1, HOP:]], dim=1)
    completed = seen + block[:, :, :HOP]
    past = torch.cat([prev, completed.reshape(batch, -1)], dim=1)
    next_pcm = torch.cat([past[:, -14 * HOP :], block[:, -1, HOP:]], dim=1)
    # The exported step is always one hop.
    prefix = (
        past[:, None, :]
        if torch.onnx.is_in_onnx_export()
        else past.unfold(1, N - HOP, HOP)
    )
    return torch.cat([prefix, block[:, :, HOP:]], dim=2) * win, next_pcm


class RollingSpectrum(nn.Module):
    state_size = N - HOP + LAG * BINS

    def __init__(self, window, dimension):
        super().__init__()
        if window not in (256, N):
            raise ValueError("expected the current or trailing window")
        self.window = window
        win = torch.hann_window(N, dtype=torch.float64)
        win[-HOP:] /= torch.hann_window(2 * HOP, dtype=torch.float64)[HOP:]
        self.register_buffer("win", win.float())
        # Eight fine coordinates per coarse bin, current and signed change.
        self.project = nn.Linear(2 * 8 * 12, dimension, bias=False)
        nn.init.zeros_(self.project.weight)

    def observe(self, real, imag, state):
        b, t, _ = real.shape
        # Both transforms accumulate in FP64 before the persistent samples
        # and learned features round to FP32. This matters for near-null
        # spectral coordinates after subtractive cancellation.
        real, imag = real.double(), imag.double()
        if torch.onnx.is_in_onnx_export():
            # The native runtime disallows one-sided inverse transforms.
            # Restore the conjugate half explicitly, excluding DC/Nyquist.
            re = torch.cat([real, real[..., 1:-1].flip(-1)], -1)
            im = torch.cat([imag, -imag[..., 1:-1].flip(-1)], -1)
            full = _Inverse.apply(torch.stack([re, im], -1))
            block = full.reshape(b, t, 256, 2)[..., 0]
        else:
            block = torch.fft.irfft(torch.complex(real, imag), n=256)
        block = block.float()
        windowed, pcm = trailing(block, state, self.win)
        if self.window == 256:
            windowed = F.pad(block, (0, N - 256))
        windowed = windowed.double()
        if torch.onnx.is_in_onnx_export():
            z = _Forward.apply(windowed.unsqueeze(-1)).reshape(b, t, BINS, 2)
            power = z[..., 0].square() + z[..., 1].square()
        else:
            ft = torch.fft.rfft(windowed)
            power = ft.real.square() + ft.imag.square()
        level = power[:, :, 8:172].mean(-1, keepdim=True)
        # Linear near zero magnitude, bounded at isolated peaks. Avoid
        # amplifying small FFT cancellation errors with a logarithmic knee.
        value = (power / (power + level + 1e-8)).sqrt().float()
        history = state[:, N - HOP :].reshape(b, LAG, BINS)
        available = torch.cat([history, value], dim=1)
        features = torch.stack([value, value - available[:, :-LAG]], dim=2)
        future = torch.cat([pcm, available[:, -LAG:].reshape(b, LAG * BINS)], dim=1)
        return features, future

    def forward(self, real, imag, state, gather):
        b, t, _ = real.shape
        # The front end consumes observations only. No model prediction is
        # fed back here, and no loss can backpropagate into an earlier crop.
        with torch.no_grad():
            features, next_state = self.observe(real, imag, state)
            each = F.pad(features, (3, 4)).reshape(b, t, 2, 129, 8).transpose(3, 4)
            groups = (each @ gather).reshape(b, t, 16, 16, 12).transpose(2, 3)
            inputs = groups.reshape(b, t, 16, 192)
        return self.project(inputs).reshape(b, t, -1), next_state
