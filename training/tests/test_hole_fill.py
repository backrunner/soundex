"""P122 retained-band hole filling: gating, placement and scope.
SPDX-License-Identifier: Apache-2.0
"""

import numpy as np

from evaluation import hole_fill
from models.envelope_predictor import BANDS, CALIBRATION, band_index, bin_hz, stft_power

RATE = 48000


def _input(seconds=1.0, seed=0):
    rng = np.random.default_rng(seed)
    power, spec = stft_power(rng.normal(0, 0.05, int(seconds * RATE)))
    return power, spec


def _band_bins(b):
    return np.nonzero(band_index(RATE) == b)[0]


def test_no_fill_without_predicted_deficit():
    power, spec = _input()
    target = np.full((len(power), BANDS), -14.0)  # Far below present energy.
    out = hole_fill.fill(
        spec, power, target, np.ones(len(power), bool), np.full(len(power), 20000.0), RATE
    )
    assert np.array_equal(out, spec)


def test_zeroed_band_below_cutoff_is_refilled_and_holes_get_more():
    power, spec = _input(seed=1)
    b = 25  # A wide band (several bins) so holes and kept bins are both well populated.
    bins = _band_bins(b)
    want_band = power[:, bins].sum(1)  # The band's original energy.
    holed = spec.copy()
    holed[:, bins[: len(bins) // 2 + 1]] *= 1e-4  # Zero most of the band.
    hpower = np.abs(holed) ** 2 * CALIBRATION
    target = np.full((len(power), BANDS), -14.0)
    target[:, b] = np.log10(np.maximum(want_band - hpower[:, bins].sum(1), 1e-30))
    out = hole_fill.fill(
        holed, hpower, target, np.ones(len(power), bool), np.full(len(power), 20000.0), RATE
    )
    added = np.abs(out - holed) ** 2 * CALIBRATION
    holes, kept = bins[: len(bins) // 2 + 1], bins[len(bins) // 2 + 1 :]
    assert added[:, holes].mean() > 3 * max(added[:, kept].mean(), 1e-30)
    restored = (np.abs(out[:, bins]) ** 2 * CALIBRATION).sum(1)
    assert np.median(10 * np.log10(restored / want_band)) > -3


def test_bands_above_cutoff_are_untouched():
    power, spec = _input(seed=2)
    target = np.full((len(power), BANDS), 0.0)  # Huge predicted deficits everywhere.
    cutoff = np.full(len(power), 8000.0)
    out = hole_fill.fill(spec, power, target, np.ones(len(power), bool), cutoff, RATE)
    hz = bin_hz(RATE)
    assert np.array_equal(out[:, hz > 8200], spec[:, hz > 8200])
    assert np.array_equal(out[:, hz < 4000], spec[:, hz < 4000])
