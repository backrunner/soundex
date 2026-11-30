"""P122 retained-band hole filling (Python proxy, zero training).

Codecs zero or coarsely quantize cells below their cutoff (P120: 14% of
retained-band cells more than 10 dB short, 25% for MP3 64). The envelope model
already predicts the missing energy of every half-ERB band >= 4 kHz, retained
bands included, and the fill discards it below the detector cutoff. This stage
uses it there, per channel and frame on the deployment grid:

* bands >= 4 kHz lying wholly below the detector cutoff, in frames where the
  detector requests enhancement;
* predicted missing energy passes the envelope soft gate ([0, 6] dB on
  missing/present band energy), so only bands that lost much of their energy
  are touched and lossless input (identity-trained: no deficit) stays dry;
* the energy goes only to holes - cells more than 10 dB below the band's
  expected per-bin level (the registered hole ruler's definition) - in
  proportion to their shortfall; bins that kept their content receive nothing,
  and a band without such cells is left alone;
* the source is noise with a fixed seed (codec noise filling).

Constants are fixed here before any evaluation. SPDX-License-Identifier: Apache-2.0
"""

import numpy as np

from models.envelope_predictor import BANDS, CALIBRATION, LOW_HZ, band_index, bin_hz

GATE_DB = (0.0, 6.0)
HOLE_DB = 10.0  # As evaluation.stereo_detail.HOLE_DB.
SEED = 122


def fill(spec, power, target, needs, bandwidth_hz, rate, seed=SEED):
    """Return a copy of one channel's spectrum with retained-band holes filled.

    spec/power: [frames, bins] complex STFT and calibrated power of the input;
    target: [frames, BANDS] predicted absolute log10 missing energy (band_deficit);
    needs/bandwidth_hz: detector outputs per frame."""
    hz = bin_hz(rate)
    ids = band_index(rate)
    resolution = (rate / 2) / (len(hz) - 1)
    rng = np.random.default_rng(seed)
    out = spec.copy()
    top = np.array(
        [np.nonzero(ids == b)[0].max() if (ids == b).any() else -1 for b in range(BANDS)]
    )
    for t in np.nonzero(needs)[0]:
        cut = int(np.clip(round(bandwidth_hz[t] / resolution), 1, len(hz) - 1))
        for b in np.nonzero((top >= 0) & (top <= cut))[0]:
            sel = np.nonzero((ids == b) & (hz >= LOW_HZ))[0]
            present = power[t, sel]
            want = 10 ** target[t, b]
            ratio = 10 * np.log10(max(want, 1e-30) / max(present.sum(), 1e-30))
            want *= float(np.clip((ratio - GATE_DB[0]) / (GATE_DB[1] - GATE_DB[0]), 0.0, 1.0))
            if want <= 0:
                continue
            expected = (present.sum() + want) / len(sel)
            # Only cells HOLE_DB below the expected level are holes (the registered ruler's
            # definition); bins that kept their content receive nothing.
            short = np.where(present < expected * 10 ** (-HOLE_DB / 10), expected - present, 0.0)
            if short.sum() <= 0:
                continue
            add = want * short / short.sum()
            phase = np.exp(2j * np.pi * rng.random(len(sel)))
            out[t, sel] += np.sqrt(add / CALIBRATION) * phase
    return out
