"""P120 stereo-gate calibration on TRAIN material (rule fixed before running).

The first stereo gate ([3, 9] dB of collapse depth) fired on about 10% of clean
treble frame-bands on the exposed development panels, because natural treble is
sometimes a few dB narrower than the 1.5-4 kHz anchor. The gate start is
recalibrated here on TRAIN works only (the P115 train split; no evaluation
panel), by a rule written before this script was run:

    gate start = 99th percentile of clean-input collapse depth (anchor log ratio
    minus the band's smoothed log ratio, dB) over all live 8-20 kHz half-ERB
    frame-bands, rounded up to 0.5 dB; gate end = start + 6 dB.

Codec inputs (all nine non-held-out codecs) are reported beside it to show how
much collapse the calibrated gate leaves to restore.
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.audio_prep import align_codec_pair, encode_decode_ffmpeg  # noqa: E402
from data.protocol import load_recipe_from_profile  # noqa: E402
from evaluation import stereo_fill as sf_  # noqa: E402
from models.envelope_predictor import band_matrix, bin_hz, stft_power  # noqa: E402
from scripts import run_envelope_diverse_p115 as p115  # noqa: E402

REGISTRATION = p115.REPO / "data/runs/envelope-diverse-p115-20261129/registration.json"
WORKS, SECONDS, SEED = 160, 20.0, 120
PERCENTILE, ROUND, WIDTH = 99.0, 0.5, 6.0


def depths(left, right, rate):
    sl, sr = stft_power(left)[1], stft_power(right)[1]
    mid, side = (sl + sr) / 2, (sl - sr) / 2
    m = band_matrix(rate)
    em, es = sf_._band_energy(mid, m), sf_._band_energy(side, m)
    band = sf_.smoothed_log_ratio(es, em, rate)
    anchor = sf_.anchor_ratio(mid, side, rate)
    hz = bin_hz(rate)
    centers = (hz[:, None] * m).sum(0) / np.maximum(m.sum(0), 1)
    hf = (centers >= 8000) & (centers < 20000)
    live = em[:, hf] > 1e-12
    return (10 * (anchor[:, None] - band))[:, hf][live]


def _work(task):
    work, index = task
    os.environ["PATH"] = str(Path(p115.FFMPEG).parent) + os.pathsep + os.environ["PATH"]
    recipe = load_recipe_from_profile(p115.PROFILE)
    codecs = [c for c in recipe.codecs if not c.held_out]
    info = sf.info(work["path"])
    if info.channels < 2:
        return None
    rng = np.random.default_rng([SEED, index])
    length = min(int(SECONDS * info.samplerate), info.frames)
    start = int(rng.uniform(0.1, 0.9) * max(info.frames - length, 0))
    audio, sr = sf.read(work["path"], start=start, frames=length, dtype="float32", always_2d=True)
    rate = (44100, 48000)[index % 2]
    g = math.gcd(sr, rate)
    clean = np.ascontiguousarray(
        resample_poly(audio[:, :2], rate // g, sr // g, axis=0), np.float32
    )
    out = {"identity": depths(clean[:, 0].astype(np.float64), clean[:, 1].astype(np.float64), rate)}
    codec = codecs[index % len(codecs)]
    pair = align_codec_pair(clean, encode_decode_ffmpeg(clean, rate, codec), rate, recipe)
    d = pair.degraded.astype(np.float64)
    out[codec.id] = depths(d[:, 0], d[:, 1], rate)
    return {k: v.astype(np.float32) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    reg = json.loads(REGISTRATION.read_text())
    train = [w for w in reg["works"] if w["split"] == "train"]
    rng = np.random.default_rng(SEED)
    picks = [train[int(i)] for i in rng.choice(len(train), WORKS, replace=False)]
    pools = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(_work, [(w, i) for i, w in enumerate(picks)]):
            for k, v in (r or {}).items():
                pools.setdefault(k, []).append(v)
    values = {k: np.concatenate(v) for k, v in pools.items()}
    start = math.ceil(float(np.percentile(values["identity"], PERCENTILE)) / ROUND) * ROUND
    report = {
        "rule": f"gate start = p{PERCENTILE:g} of clean collapse depth, rounded up to {ROUND} dB; end = start + {WIDTH} dB",
        "train_works": WORKS,
        "gate_db": [start, start + WIDTH],
        "clean_frame_bands_above_start": float(np.mean(values["identity"] > start)),
        "depth_percentiles_db": {
            k: dict(
                zip(
                    ("p10", "p50", "p90", "p99"),
                    np.percentile(v, [10, 50, 90, 99]).round(2).tolist(),
                    strict=True,
                )
            )
            for k, v in sorted(values.items())
        },
        "share_above_start": {
            k: round(float(np.mean(v > start)), 3) for k, v in sorted(values.items())
        },
        "share_fully_open": {
            k: round(float(np.mean(v > start + WIDTH)), 3) for k, v in sorted(values.items())
        },
    }
    (a.out / "calibration.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
