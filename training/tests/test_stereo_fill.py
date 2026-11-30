"""P120 stereo restoration: mono compatibility, causality and gating.
SPDX-License-Identifier: Apache-2.0
"""

import numpy as np

from evaluation import stereo_fill as sf_
from models.envelope_predictor import stft_power

RATE = 48000


def _specs(width, seed=0, seconds=2.0, collapse_above=None):
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    common = rng.normal(0, 0.05, n)
    left = common + width * rng.normal(0, 0.05, n)
    right = common + width * rng.normal(0, 0.05, n)
    sl, sr = stft_power(left)[1], stft_power(right)[1]
    if collapse_above is not None:
        hz = np.fft.rfftfreq(256, 1 / RATE)
        mid = (sl + sr) / 2
        sl[:, hz >= collapse_above] = mid[:, hz >= collapse_above]
        sr[:, hz >= collapse_above] = mid[:, hz >= collapse_above]
    return sl, sr


def test_mid_is_unchanged():
    sl, sr = _specs(0.5, collapse_above=8000)
    ol, orr = sf_.restore(sl, sr, RATE)
    assert np.allclose(ol + orr, sl + sr)


def test_collapsed_treble_gains_side_and_intact_band_is_untouched():
    sl, sr = _specs(0.5, collapse_above=8000)
    ol, orr = sf_.restore(sl, sr, RATE)
    hz = np.fft.rfftfreq(256, 1 / RATE)
    side_before = np.abs((sl - sr) / 2)[:, hz >= 9000].mean()
    side_after = np.abs((ol - orr) / 2)[:, hz >= 9000].mean()
    assert side_before < 1e-9 < side_after
    low = (hz >= 1000) & (hz < 4000)
    assert np.allclose(ol[:, low], sl[:, low]) and np.allclose(orr[:, low], sr[:, low])


def test_uncollapsed_stereo_is_mostly_gated_off():
    sl, sr = _specs(0.5, seed=3)
    ol, _ = sf_.restore(sl, sr, RATE)
    change = np.abs(ol - sl).sum() / np.abs(sl).sum()
    assert change < 0.01


def test_is_causal():
    sl, sr = _specs(0.5, collapse_above=8000, seed=4)
    base = sf_.restore(sl, sr, RATE)[0]
    sl2 = sl.copy()
    sl2[400:] *= 3.0
    after = sf_.restore(sl2, sr, RATE)[0]
    assert np.allclose(base[:400], after[:400])
