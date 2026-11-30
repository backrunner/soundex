"""Stereo-width and hole rulers: correct-reference behaviour and directions.
SPDX-License-Identifier: Apache-2.0
"""

import numpy as np

from evaluation import stereo_detail as sd

RATE = 48000


def _stereo(seconds=3.0, seed=0, width=0.5):
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    common = rng.normal(0, 0.05, n)
    left = common + width * rng.normal(0, 0.05, n)
    right = common + width * rng.normal(0, 0.05, n)
    return np.stack([left, right], 1)


def test_reference_scores_zero():
    ref = _stereo()
    w = sd.width_scores(ref, ref, RATE)
    assert w["width_abs_side_mid_error_db"] == 0 and w["width_abs_coherence_error"] == 0
    h = sd.hole_scores(ref, ref, ref, RATE)
    assert h["hole_fraction"] == 0


def test_mono_collapse_is_narrower_and_more_coherent():
    ref = _stereo()
    mono = np.repeat(ref.mean(1, keepdims=True), 2, 1)
    w = sd.width_scores(mono, ref, RATE)
    for band in w["bands"].values():
        if band["side_mid_error_db"] is not None:
            assert band["side_mid_error_db"] < -20
            assert band["coherence_error"] > 0.1


def test_weak_reference_side_is_undefined():
    ref = np.repeat(_stereo()[:, :1], 2, 1)  # Reference side is exactly zero.
    w = sd.width_scores(_stereo(), ref, RATE)
    assert all(b["side_mid_error_db"] is None for b in w["bands"].values())
    assert w["width_abs_side_mid_error_db"] is None


def test_holes_count_retained_band_shortfall():
    ref = _stereo(seed=1)
    spec = np.fft.rfft(ref, axis=0)
    hz = np.fft.rfftfreq(len(ref), 1 / RATE)
    holed = spec.copy()
    holed[(hz > 6000) & (hz < 7000)] *= 1e-3  # A 60 dB hole inside the retained band.
    cand = np.fft.irfft(holed, len(ref), axis=0)
    h = sd.hole_scores(cand, ref, ref, RATE)
    assert h["hole_fraction"] > 0.01 and h["hole_shortfall_db"] > 20
