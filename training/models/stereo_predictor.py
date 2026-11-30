"""P121 causal stereo-side predictor for the retained treble.

Same causal GRU backbone and deployment STFT (FFT 256, hop 128) as the envelope
predictor, but the input carries both the mid and the side spectrum of the
current frame: per-bin log10 power of mid and of side, each relative to the mid's
sub-4 kHz loudness reference, the reference itself and a sample-rate flag
(2 x 129 + 2 = 260 values). The output is the half-ERB band log10 side *deficit*
(reference side energy missing from the input) relative to the same reference.
Synthesis reuses the P120 delayed-mid decorrelator.
SPDX-License-Identifier: Apache-2.0
"""

import numpy as np
from torch import nn

from models.envelope_predictor import BANDS, FFT_SIZE, LOG_FLOOR, LOW_HZ, bin_hz

INPUT = 2 * (FFT_SIZE // 2 + 1) + 2


def ms_features(power_mid, power_side, rate):
    """[frames, 260] features and the per-frame log10 loudness reference."""
    low = bin_hz(rate) < LOW_HZ
    ref = np.log10(power_mid[:, low].mean(-1) + LOG_FLOOR)
    flag = np.full(len(power_mid), 1.0 if rate == 48000 else 0.0)
    return (
        np.concatenate(
            [
                np.log10(power_mid + LOG_FLOOR) - ref[:, None],
                np.log10(power_side + LOG_FLOOR) - ref[:, None],
                ref[:, None] / 10,
                flag[:, None],
            ],
            -1,
        ),
        ref,
    )


class StereoPredictor(nn.Module):
    """Causal GRU: one frame in, one frame out; outputs log10 side deficit per band."""

    def __init__(self, hidden=128, layers=2):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        self.inp = nn.Sequential(nn.Linear(INPUT, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True)
        self.out = nn.Linear(hidden, BANDS)

    def forward(self, x, state=None):
        y, state = self.gru(self.inp(x), state)
        return self.out(y), state
