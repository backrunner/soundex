"""P120 stereo-width restoration for the collapsed treble (Python proxy).

Codec channel coupling (Vorbis point stereo, MP3 joint stereo) collapses the
side signal above about 8 kHz while the image below 4 kHz survives (P120
diagnosis). This stage runs on the deployment STFT grid (FFT 256, hop 128) after
the envelope fill and before synthesis, per frame and causally:

* mid M = (L + R) / 2 is never changed (mono compatibility, loudness);
* target side energy per half-ERB band >= 4 kHz = r * E_M(band), where r is the
  side/mid ratio of the intact 1.5-4 kHz anchor region, smoothed causally
  (one-pole, 100 ms) in the log domain and capped at 0 dB (side <= mid); the
  ``oracle`` mode uses the reference's own per-frame band side energy instead;
* the side deficit max(target - present, 0) passes a soft gate ([21.5, 27.5] dB,
  calibrated on clean TRAIN material by a pre-stated rule) on the
  persistent collapse depth (target minus the band's own causally smoothed
  side/mid ratio), so natural per-frame fluctuation does not trigger it, and is
  synthesized from mid delayed by a
  fixed, seeded 2-8 hops per band (pseudo-stereo decorrelation; on the STFT grid
  a delay of whole hops is exact), with gain capped at the delayed mid's level.

All constants are fixed here before evaluation and none is fitted to a
recording. SPDX-License-Identifier: Apache-2.0
"""

import numpy as np

from models.envelope_predictor import BANDS, CALIBRATION, HOP, band_matrix, bin_hz

ANCHOR_HZ = (1500.0, 4000.0)
SMOOTH_MS = 100.0
# Calibrated on clean TRAIN material (calibrate_stereo_gate_p120.py: p99 clean depth 21.36 dB).
GATE_DB = (21.5, 27.5)
MAX_RATIO_DB = 0.0
MAX_GAIN = 1.0  # Side fill never exceeds the delayed mid (onsets, silence).
DELAY_HOPS = np.random.default_rng(120).integers(2, 9, BANDS)  # Per half-ERB band, fixed.
FLOOR = 1e-30


def _band_energy(x, m):
    return (np.abs(x) ** 2 * CALIBRATION) @ m


def smoothed_log_ratio(es, em, rate):
    """Causal one-pole (SMOOTH_MS) smoothing of log10 side/mid energy ratios.

    es, em: [frames] or [frames, bands]; frames with silent mid keep the previous
    estimate. Returns log10 ratios capped at MAX_RATIO_DB."""
    raw = np.log10((es + FLOOR) / (em + FLOOR))
    alpha = 1.0 - np.exp(-HOP / rate / (SMOOTH_MS / 1000.0))
    out = np.empty_like(raw)
    state = np.full(raw.shape[1:], np.nan)
    for t in range(len(raw)):
        live = em[t] > 1e-20
        fresh = live & np.isnan(state)
        state = np.where(fresh, raw[t], state)
        state = np.where(live & ~fresh, state + alpha * (raw[t] - state), state)
        out[t] = np.where(np.isnan(state), MAX_RATIO_DB / 10, state)
    return np.minimum(out, MAX_RATIO_DB / 10)


def anchor_ratio(mid, side, rate):
    """Causally smoothed log10 side/mid energy ratio of the anchor region per frame."""
    hz = bin_hz(rate)
    sel = (hz >= ANCHOR_HZ[0]) & (hz < ANCHOR_HZ[1])
    em = (np.abs(mid[:, sel]) ** 2).sum(1)
    es = (np.abs(side[:, sel]) ** 2).sum(1)
    return smoothed_log_ratio(es, em, rate)


def delayed_mid(mid, rate):
    """Mid delayed by each band's fixed whole-hop delay (zeros before the stream start)."""
    ids = _band_ids(rate)
    out = np.zeros_like(mid)
    for b in range(BANDS):
        sel = ids == b
        d = int(DELAY_HOPS[b])
        if sel.any() and d < len(mid):
            out[d:, sel] = mid[:-d, sel]
    return out


def _band_ids(rate):
    m = band_matrix(rate)
    ids = np.full(m.shape[0], -1)
    rows, cols = np.nonzero(m)
    ids[rows] = cols
    return ids


def restore(spec_left, spec_right, rate, mode="anchor", reference=None):
    """Return (left, right) spectra with restored treble side; ``reference`` is a
    (left, right) pair of reference spectra for ``mode='oracle'``."""
    mid, side = (spec_left + spec_right) / 2, (spec_left - spec_right) / 2
    m = band_matrix(rate)
    em, es = _band_energy(mid, m), _band_energy(side, m)
    band_ratio = smoothed_log_ratio(es, em, rate)  # Persistent width of each band.
    if mode == "anchor":
        target_ratio = anchor_ratio(mid, side, rate)[:, None]
        target = 10**target_ratio * em
    elif mode == "oracle":
        ref_side = (reference[0] - reference[1]) / 2
        ref_mid = (reference[0] + reference[1]) / 2
        target = _band_energy(ref_side, m)
        target_ratio = smoothed_log_ratio(target, _band_energy(ref_mid, m), rate)
    else:
        raise ValueError("unknown stereo mode")
    # Gate on persistent collapse depth (smoothed ratios), not per-frame fluctuation.
    depth_db = 10 * (target_ratio - band_ratio)
    gate = np.clip((depth_db - GATE_DB[0]) / (GATE_DB[1] - GATE_DB[0]), 0.0, 1.0)
    want = np.maximum(target - es, 0.0) * gate
    source = delayed_mid(mid, rate)
    ed = _band_energy(source, m)
    gain = np.sqrt(want / np.maximum(ed, FLOOR))
    gain = np.where(ed > 1e-20, np.minimum(gain, MAX_GAIN), 0.0)
    ids = _band_ids(rate)
    per_bin = np.zeros_like(np.abs(mid))
    valid = ids >= 0
    per_bin[:, valid] = gain[:, ids[valid]]
    side = side + per_bin * source
    return mid + side, mid - side


def predict_side_deficit(model, input_left, input_right, rate, context=(256, 32)):
    """P121: absolute log10 side deficit per half-ERB band from the codec input's mid/side
    spectra, with bounded GRU context (two staggered instances, as the envelope)."""
    import torch

    from evaluation import envelope_fill as ef
    from models.stereo_predictor import ms_features

    mid, side = (input_left + input_right) / 2, (input_left - input_right) / 2
    x, ref = ms_features(np.abs(mid) ** 2 * CALIBRATION, np.abs(side) ** 2 * CALIBRATION, rate)
    period, warmup = context
    n, half = len(x), period // 2
    with torch.no_grad():
        y0 = ef._chunked(model, x.astype(np.float32), list(range(0, n, period)))
        y1 = ef._chunked(model, x.astype(np.float32), [0, *range(half, n, period)])
    a0, a1 = ef.context_ages(n, period)
    w0, w1 = ef.context_weight(a0, period, warmup), ef.context_weight(a1, period, warmup)
    early = np.arange(n) < half
    w0, w1 = np.where(early, 1.0, w0), np.where(early, 0.0, w1)
    return w0[:, None] * y0 + w1[:, None] * y1 + ref[:, None]


def restore_learned(
    spec_left, spec_right, input_left, input_right, rate, deficit, bandwidth_hz, needs, warmup=32
):
    """P121 learned side restoration in bands wholly below the cutoff.

    Target side energy = input side + predicted deficit; the fill is what the current
    spectra (after envelope and hole filling) still lack, through the envelope soft gate
    ([0, 6] dB on fill/present side), synthesized from delayed mid with capped gain.
    Frames before `warmup` or without a detector request are untouched."""
    from models.envelope_predictor import band_index

    m = band_matrix(rate)
    side_in = _band_energy((input_left - input_right) / 2, m)
    mid, side = (spec_left + spec_right) / 2, (spec_left - spec_right) / 2
    es = _band_energy(side, m)
    want = np.maximum(side_in + 10**deficit - es, 0.0)
    ratio_db = 10 * np.log10((want + FLOOR) / (es + FLOOR))
    gate = np.clip((ratio_db - 0.0) / 6.0, 0.0, 1.0)
    ids = band_index(rate)
    resolution = (rate / 2) / (len(ids) - 1)
    top = np.array(
        [np.nonzero(ids == b)[0].max() if (ids == b).any() else 10**9 for b in range(BANDS)]
    )
    cut = np.clip(np.round(bandwidth_hz / resolution), 1, len(ids) - 1)
    allowed = (
        (top[None, :] <= cut[:, None]) & needs[:, None] & (np.arange(len(needs)) >= warmup)[:, None]
    )
    want = want * gate * allowed
    source = delayed_mid(mid, rate)
    ed = _band_energy(source, m)
    gain = np.where(ed > 1e-20, np.minimum(np.sqrt(want / np.maximum(ed, FLOOR)), MAX_GAIN), 0.0)
    per_bin = np.zeros_like(np.abs(mid))
    valid = ids >= 0
    per_bin[:, valid] = gain[:, ids[valid]]
    side = side + per_bin * source
    return mid + side, mid - side
