"""P120 exploration: does a side-versus-mid bandwidth gap identify codec stereo coupling?

The energy-ratio collapse detector confuses codec coupling with naturally centred
treble. Joint/point stereo removes the side above a frequency while the mid
continues, so the side's bandwidth (the soundex-dsp detector scan: highest bin
above the frame's own peak - 60 dB, one-pole alpha 0.1) should sit well below
the mid's. This exploration measures the smoothed gap (mid bandwidth minus side
bandwidth, Hz) per frame on TRAIN works (P115 train split), clean and through each
non-held-out codec. Exploration only: no threshold is chosen here.
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation import envelope_fill as ef  # noqa: E402
from models.envelope_predictor import FFT_SIZE, HOP, stft_power  # noqa: E402
from scripts import calibrate_stereo_gate_p120 as cal  # noqa: E402


def bandwidth_gap(left, right, rate):
    sl, sr = stft_power(left)[1], stft_power(right)[1]
    mid, side = (sl + sr) / 2, (sl - sr) / 2
    pcm = (left + right) / 2
    padded = np.concatenate([np.zeros(FFT_SIZE - HOP), pcm, np.zeros(len(mid) * HOP - len(pcm))])
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::HOP][: len(mid)]
    bw_mid, _ = ef.detector(mid, frames, rate)
    # Side scanned against the mid peak, so a mono signal has no side bandwidth.
    log_mid = 20 * np.log10(np.maximum(np.abs(mid), 1e-10))
    log_side = 20 * np.log10(np.maximum(np.abs(side), 1e-10))
    resolution = (rate / 2) / (mid.shape[1] - 1)
    bw_side, smoothed = np.zeros(len(mid)), 0.0
    for t in range(len(mid)):
        above = np.nonzero(log_side[t, 1:] > log_mid[t].max() - 60.0)[0]
        detected = (above[-1] + 1) * resolution if len(above) else 0.0
        smoothed = detected if smoothed == 0.0 else 0.1 * detected + 0.9 * smoothed
        bw_side[t] = smoothed
    keep = bw_mid > 2000
    return (bw_mid - bw_side)[keep], bw_mid[keep]


def _work(task):
    work, index = task
    import math
    import os

    import soundfile as sf
    from scipy.signal import resample_poly

    from data.audio_prep import align_codec_pair, encode_decode_ffmpeg
    from data.protocol import load_recipe_from_profile

    os.environ["PATH"] = str(Path(cal.p115.FFMPEG).parent) + os.pathsep + os.environ["PATH"]
    recipe = load_recipe_from_profile(cal.p115.PROFILE)
    codecs = [c for c in recipe.codecs if not c.held_out]
    info = sf.info(work["path"])
    if info.channels < 2:
        return None
    rng = np.random.default_rng([cal.SEED, index])
    length = min(int(cal.SECONDS * info.samplerate), info.frames)
    start = int(rng.uniform(0.1, 0.9) * max(info.frames - length, 0))
    audio, sr = sf.read(work["path"], start=start, frames=length, dtype="float32", always_2d=True)
    rate = (44100, 48000)[index % 2]
    g = math.gcd(sr, rate)
    clean = np.ascontiguousarray(
        resample_poly(audio[:, :2], rate // g, sr // g, axis=0), np.float32
    )
    out = {
        "identity": bandwidth_gap(
            clean[:, 0].astype(np.float64), clean[:, 1].astype(np.float64), rate
        )[0]
    }
    codec = codecs[index % len(codecs)]
    pair = align_codec_pair(clean, encode_decode_ffmpeg(clean, rate, codec), rate, recipe)
    d = pair.degraded.astype(np.float64)
    out[codec.id] = bandwidth_gap(d[:, 0], d[:, 1], rate)[0]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    reg = json.loads(cal.REGISTRATION.read_text())
    train = [w for w in reg["works"] if w["split"] == "train"]
    rng = np.random.default_rng(cal.SEED)
    picks = [train[int(i)] for i in rng.choice(len(train), cal.WORKS, replace=False)]
    pools = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(_work, [(w, i) for i, w in enumerate(picks)]):
            for k, v in (r or {}).items():
                pools.setdefault(k, []).append(v)
    report = {}
    for k, v in sorted(pools.items()):
        frames = np.concatenate(v)
        per_rec = np.array([np.median(x) for x in v if len(x)])
        report[k] = {
            "frame_gap_hz_p10_50_90_99": np.percentile(frames, [10, 50, 90, 99]).round(0).tolist(),
            "recording_median_gap_hz_p10_50_90": np.percentile(per_rec, [10, 50, 90])
            .round(0)
            .tolist(),
            "share_frames_gap_over_2k": round(float(np.mean(frames > 2000)), 3),
            "share_frames_gap_over_4k": round(float(np.mean(frames > 4000)), 3),
            "recordings": len(per_rec),
        }
    (a.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
