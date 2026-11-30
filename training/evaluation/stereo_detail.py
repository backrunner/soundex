"""Stereo-width and retained-band detail rulers (registered before any candidate).

P120 diagnosis: codecs collapse the stereo image of the retained treble and
leave spectral holes below their cutoff, and neither shows up in the P107
missing-band rulers. These rulers score a stereo candidate against the aligned
lossless reference on the P107 analysis grid (2048-sample Hann, hop 512,
calibrated PCM mean-square units). All constants are fixed here, before any
stereo or hole-filling candidate exists; none is fitted to a recording.

* Width, per fixed band: side/mid energy ratio error (candidate minus
  reference, dB) and inter-channel coherence error (time-averaged cross-spectrum
  magnitude over 8-frame blocks). Bands where the reference side is weaker than
  -90 dBFS are undefined, and the reference side level in dBFS is reported so
  weak bands are not over-read.
* Detail: within the retained band (4 kHz to the P107 missing-region start),
  the fraction of active time-frequency cells more than 10 dB below the
  reference, and their mean shortfall in dB.

Relative scores do not establish audibility; listening is separate.
SPDX-License-Identifier: Apache-2.0
"""

import numpy as np

from evaluation import missing_band as mb

VERSION = "soundex-stereo-detail-v1"
BANDS = (
    (1000, 2000),
    (2000, 4000),
    (4000, 8000),
    (8000, 11000),
    (11000, 14000),
    (14000, 17000),
    (17000, 20000),
)
SCORED_FROM_HZ = 4000  # Summary width errors average bands at or above this frequency.
BLOCK = 8  # STFT frames per coherence block (about 85-93 ms).
SIDE_FLOOR_DBFS = -90.0  # Reference side weaker than this leaves a band undefined.
HOLE_DB = 10.0
ACTIVE_BIN = 1e-10  # -100 dB re unit mean square per cell (as P107 ACTIVE_BAND_MS).


def band_name(lo, hi):
    return f"{lo // 1000}-{hi // 1000}k"


def _width(x, hz):
    """Per band: (side/mid dB, coherence, side dBFS) of a [2, frame, bin] spectrum."""
    mid, side = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2
    blocks = x.shape[1] // BLOCK
    out = {}
    for lo, hi in BANDS:
        sel = (hz >= lo) & (hz < hi)
        em = float(np.mean(np.sum(np.abs(mid[:, sel]) ** 2, -1)))
        es = float(np.mean(np.sum(np.abs(side[:, sel]) ** 2, -1)))
        left = x[0][: blocks * BLOCK, sel].reshape(blocks, BLOCK, -1)
        right = x[1][: blocks * BLOCK, sel].reshape(blocks, BLOCK, -1)
        cross = np.abs((left * right.conj()).sum(1)).sum()
        power = np.sqrt((np.abs(left) ** 2).sum(1) * (np.abs(right) ** 2).sum(1)).sum()
        out[band_name(lo, hi)] = (
            10 * np.log10((es + 1e-30) / (em + 1e-30)) if em > 1e-20 else None,
            float(cross / power) if power > 1e-20 else None,
            10 * np.log10(es + 1e-30),
        )
    return out


def width_scores(candidate, reference, rate):
    """Side/mid and coherence errors per band and their means over bands >= 4 kHz."""
    if np.shape(candidate) != np.shape(reference) or np.shape(reference)[1] != 2:
        raise ValueError("stereo candidate and reference must share [samples, 2] geometry")
    xa, hz = mb.calibrated_stft(candidate, rate)
    xb, _ = mb.calibrated_stft(reference, rate)
    wa, wb = _width(xa, hz), _width(xb, hz)
    bands, sm, coh = {}, [], []
    for lo, hi in BANDS:
        name = band_name(lo, hi)
        (sa, ca, _), (sb, cb, side_dbfs) = wa[name], wb[name]
        defined = sb is not None and sa is not None and side_dbfs > SIDE_FLOOR_DBFS
        entry = {
            "side_mid_error_db": float(sa - sb) if defined else None,
            "coherence_error": float(ca - cb)
            if defined and ca is not None and cb is not None
            else None,
            "reference_side_dbfs": float(side_dbfs),
            "reference_side_mid_db": None if sb is None else float(sb),
            "reference_coherence": cb,
        }
        bands[name] = entry
        if lo >= SCORED_FROM_HZ and entry["side_mid_error_db"] is not None:
            sm.append(abs(entry["side_mid_error_db"]))
            if entry["coherence_error"] is not None:
                coh.append(abs(entry["coherence_error"]))
    return {
        "width_abs_side_mid_error_db": float(np.mean(sm)) if sm else None,
        "width_abs_coherence_error": float(np.mean(coh)) if coh else None,
        "bands": bands,
    }


def hole_scores(candidate, reference, dry, rate):
    """Retained-band hole fraction and mean shortfall (dB), channel means."""
    xa, hz = mb.calibrated_stft(candidate, rate)
    xb, _ = mb.calibrated_stft(reference, rate)
    xd, _ = mb.calibrated_stft(dry, rate)
    pa, pb = np.abs(xa) ** 2, np.abs(xb) ** 2
    mask = mb.missing_mask(np.abs(xd) ** 2, pb, hz)
    fractions, shortfalls = [], []
    for ch in range(len(mask)):
        index = np.nonzero(mask[ch])[0]
        stop = index[0] if len(index) else len(hz)
        keep = (hz >= SCORED_FROM_HZ) & (np.arange(len(hz)) < stop)
        active = pb[ch][:, keep] > ACTIVE_BIN
        d = (
            10
            * np.log10((pa[ch][:, keep] + mb.BIN_FLOOR) / (pb[ch][:, keep] + mb.BIN_FLOOR))[active]
        )
        if d.size:
            holes = d < -HOLE_DB
            fractions.append(float(holes.mean()))
            shortfalls.append(float(-d[holes].mean()) if holes.any() else 0.0)
    return {
        "hole_fraction": float(np.mean(fractions)) if fractions else None,
        "hole_shortfall_db": float(np.mean(shortfalls)) if shortfalls else None,
    }
