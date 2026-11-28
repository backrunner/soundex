"""P116 diagnosis: where does the validation-to-panel envelope gap arise?

The preserved P113 endpoints reach about -0.7 dB window bias and 5.8 dB window
RMS on their TRAIN-side validation split (`diagnose_window_bias_p116.py`), but
-5.8 dB and 10.5 dB ERB RMS on the native panel. This zero-training check runs
on the already-exposed P112 and P113 panels (as P114 did) and separates:

* feature-domain error (256-FFT bands, the training target) from rendered error
  (fill proxy, SmoothKnee, P107 ruler);
* deployment state (one GRU stream over the whole input) from training-like
  context (state reset every 224 frames with a 32-frame warmup, as the 256-frame
  training segments), and the crossfaded P116 bounded context (`bounded256`).

Diagnostic only: no candidate, threshold or improvement claim.
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation import envelope_fill as ef  # noqa: E402
from evaluation import missing_band  # noqa: E402
from evaluation.rust_bridge import read_sxa  # noqa: E402
from models.envelope_predictor import (  # noqa: E402
    ACTIVE,
    LOG_FLOOR,
    EnvelopePredictor,
    band_matrix,
    features,
    stft_power,
)
from scripts.diagnose_window_bias_p116 import (  # noqa: E402
    MISSING_DB,
    STRIDE,
    WINDOW,
    window_weights,
)
from scripts.run_envelope_native_p110 import smooth_knee  # noqa: E402
from scripts.run_envelope_p109 import DEFICIT_FLOOR_REL  # noqa: E402

REPO = ROOT.parent
GATE = (0.0, 6.0)
MODELS = {
    seed: REPO / f"data/preserved/p113-envelope-scale/p113-deficit-id25-{seed}.pth"
    for seed in (1, 2)
}
PANELS = {
    "p112_electronic": REPO / "data/runs/envelope-fresh-p112-20261124/cases.json",
    "p113_multigenre": REPO / "data/runs/envelope-scale-p113-20261124/panel/cases.json",
}
CATALOGS = {
    "p112_electronic": REPO / "data/runs/envelope-fresh-p112-20261124/evaluation-catalog.jsonl",
    "p113_multigenre": REPO / "data/runs/reserved-panel-p113-20261124/evaluation-catalog.jsonl",
}
SEGMENT, WARMUP = 256, 32
MODES = ("stream", "reset224", "bounded256")


def load(seed):
    state = torch.load(MODELS[seed], map_location="cpu", weights_only=False)
    model = EnvelopePredictor("band", state["config"]["hidden"], state["config"]["layers"])
    model.load_state_dict(state["model"])
    return model.eval()


def predict(model, power, rate, mode):
    """Absolute log10 band deficit per frame; 'reset224' restarts the GRU every 224 frames
    and keeps outputs only after a 32-frame warmup (the first chunk keeps all frames)."""
    x, ref = features(power, rate)
    xt = torch.as_tensor(x[None], dtype=torch.float32)
    if mode == "bounded256":  # P116 crossfaded bounded context (training-recipe constants).
        return ef.predict_bounded(model, power, rate, SEGMENT, WARMUP)
    with torch.no_grad():
        if mode == "stream":
            y = model(xt)[0][0]
        else:
            y = torch.zeros(len(x), model.out.out_features)
            step = SEGMENT - WARMUP
            for s in range(0, len(x), step):
                lo = max(s - WARMUP, 0)
                part = model(xt[:, lo : s + step])[0][0]
                y[s : s + step] = part[s - lo :]
    return y.double().numpy() + ref[:, None]


def feature_stats(pred, power_dry, power_ref, rate, frames):
    """Per-frame and window errors (dB) in removed bands over the scored frames."""
    m = band_matrix(rate)
    er, ed = power_ref @ m, power_dry @ m
    level = np.log10(er + LOG_FLOOR)[frames]
    target = np.log10(np.maximum(er - ed, DEFICIT_FLOOR_REL * er) + LOG_FLOOR)[frames]
    p = pred[frames]
    active = level > math.log10(ACTIVE)
    missing = (np.median(level - target, 0) < -math.log10(1 - 10 ** (MISSING_DB / 10))) & (
        active.mean(0) > 0.5
    )
    if not missing.any():
        return None
    frame = 10 * (p - target)[:, missing][active[:, missing]]
    w = window_weights()
    starts = range(0, len(p) - WINDOW + 1, STRIDE)
    wp = np.stack([w @ 10 ** p[s : s + WINDOW, missing] for s in starts])
    wt = np.stack([w @ 10 ** target[s : s + WINDOW, missing] for s in starts])
    on = wt > ACTIVE
    win = 10 * np.log10(wp[on] / wt[on])
    return {
        "frame_bias": float(frame.mean()),
        "frame_rmse": float(np.sqrt(np.mean(np.square(frame)))),
        "window_bias": float(win.mean()),
        "window_rmse": float(np.sqrt(np.mean(np.square(win)))),
        "missing_bands": int(missing.sum()),
    }


def _render(pcm, rate, target):
    original = ef.predict
    ef.predict = lambda *_: target
    try:
        out, _ = ef.fill_channel(pcm, rate, "band_deficit", model=None, gate_db=GATE)
    finally:
        ef.predict = original
    return out


def _case(task):
    panel, case, genre, render = task
    torch.set_num_threads(1)
    dry, rate = read_sxa(REPO / case["input"])
    ref, _ = read_sxa(REPO / case["ref"])
    begin, n = 89 * 128 - 128, rate * 10
    frames = slice(begin // 128 + 1, (begin + n) // 128)
    rows = []
    for seed in MODELS:
        model = load(seed)
        for mode in MODES:
            chans, waves = [], []
            for c in range(dry.shape[1]):
                pd, pr = stft_power(dry[:, c])[0], stft_power(ref[:, c])[0]
                pred = predict(model, pd, rate, mode)
                chans.append(feature_stats(pred, pd, pr, rate, frames))
                if render and seed == 1:
                    waves.append(_render(dry[:, c], rate, pred))
            defined = [s for s in chans if s is not None]
            stats = (
                {k: float(np.mean([s[k] for s in defined])) for k in defined[0]}
                if defined
                else None
            )
            scores = None
            if waves:
                wave = smooth_knee(np.stack(waves, 1))[begin : begin + n]
                scores = missing_band.score(
                    wave, ref[begin : begin + n], dry[begin : begin + n], rate
                )
            rows.append(
                {
                    "panel": panel,
                    "case": case["id"],
                    "codec": case["codec"],
                    "source": case["source"],
                    "genre": genre,
                    "seed": seed,
                    "mode": mode,
                    "feature": stats,
                    "rendered": None
                    if scores is None
                    else {
                        k: scores[k]
                        for k in ("missing_erb_rmse_db", "missing_erb_bias_db", "missing_lsd_db")
                    },
                }
            )
    return rows


POSITION_BINS = 5


def _positions(task):
    """Feature-domain window errors of stream and reset224 in consecutive 2-s parts."""
    panel, case = task
    torch.set_num_threads(1)
    dry, rate = read_sxa(REPO / case["input"])
    ref, _ = read_sxa(REPO / case["ref"])
    begin, n = 89 * 128 - 128, rate * 10
    edges = np.linspace(begin // 128 + 1, (begin + n) // 128, POSITION_BINS + 1).astype(int)
    rows = []
    for seed in MODELS:
        model = load(seed)
        for c in range(dry.shape[1]):
            pd, pr = stft_power(dry[:, c])[0], stft_power(ref[:, c])[0]
            preds = {mode: predict(model, pd, rate, mode) for mode in MODES}
            for b in range(POSITION_BINS):
                part = slice(edges[b], edges[b + 1])
                stats = {mode: feature_stats(preds[mode], pd, pr, rate, part) for mode in MODES}
                if all(stats.values()):
                    rows.append(
                        {
                            "panel": panel,
                            "source": case["source"],
                            "case": case["id"],
                            "channel": c,
                            "seed": seed,
                            "part": b,
                            **{f"{m}_{k}": v for m, s in stats.items() for k, v in s.items()},
                        }
                    )
    return rows


def positions(out, workers):
    tasks = [
        (panel, case)
        for panel, path in PANELS.items()
        for case in json.loads(path.read_text())
        if case["role"] == "paired"
    ]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(_positions, tasks):
            rows.extend(r)
    with (out / "position-records.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {}
    for seed in MODELS:
        for b in range(POSITION_BINS):
            g = defaultdict(list)
            for r in rows:
                if r["seed"] == seed and r["part"] == b:
                    g[r["source"]].append(
                        [r[f"{m}_window_{k}"] for k in ("bias", "rmse") for m in MODES]
                    )
            m = np.mean([np.mean(v, 0) for v in g.values()], 0)
            summary[f"seed{seed}/{2 * b}-{2 * b + 2}s"] = {
                **{
                    f"{mode}_window_{k}": round(float(v), 3)
                    for (k, mode), v in zip(
                        [(k, mode) for k in ("bias", "rmse") for mode in MODES], m, strict=True
                    )
                },
                "recordings": len(g),
            }
    (out / "position-summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


LONG_SECONDS, LONG_BIN_SECONDS = 64, 8


def _long(task):
    """64-s excerpt of an exposed panel original, the panel codecs, feature-domain errors of
    stream and reset224 in consecutive 8-s parts (the first 32 frames never scored)."""
    import os

    import soundfile as sf
    from scipy.signal import resample_poly

    from data.audio_prep import align_codec_pair, encode_decode_ffmpeg
    from data.protocol import load_recipe_from_profile
    from scripts import run_envelope_fresh_p112 as p112

    panel, index, source, codecs = task
    torch.set_num_threads(1)
    os.environ["PATH"] = str(Path(p112.P88["ffmpeg"]).parent) + os.pathsep + os.environ["PATH"]
    recipe = load_recipe_from_profile(Path(p112.P88["profile"]))
    info = sf.info(source["path"])
    sr = info.samplerate
    rate = (44100, 48000)[index % 2]
    length = min(LONG_SECONDS * sr, info.frames)
    start = max(0, int(0.1 * (info.frames - length)))
    audio, _ = sf.read(source["path"], start=start, frames=length, dtype="float32", always_2d=True)
    g = math.gcd(sr, rate)
    clean = np.ascontiguousarray(
        resample_poly(audio[:, :2], rate // g, sr // g, axis=0), np.float32
    )
    rows = []
    models = {seed: load(seed) for seed in MODELS}
    for codec in (k for k in recipe.codecs if k.id in codecs):
        pair = align_codec_pair(clean, encode_decode_ffmpeg(clean, rate, codec), rate, recipe)
        hop_frames = LONG_BIN_SECONDS * rate // 128
        for c in range(pair.clean.shape[1]):
            pd = stft_power(pair.degraded[:, c].astype(np.float64))[0]
            pr = stft_power(pair.clean[:, c].astype(np.float64))[0]
            for seed, model in models.items():
                preds = {mode: predict(model, pd, rate, mode) for mode in MODES}
                for b in range(len(pd) // hop_frames):
                    part = slice(max(b * hop_frames, WARMUP), (b + 1) * hop_frames)
                    stats = {mode: feature_stats(preds[mode], pd, pr, rate, part) for mode in MODES}
                    if all(stats.values()):
                        rows.append(
                            {
                                "panel": panel,
                                "source": source["audio_sha256"],
                                "codec": codec.id,
                                "channel": c,
                                "seed": seed,
                                "part": b,
                                **{f"{m}_{k}": v for m, s in stats.items() for k, v in s.items()},
                            }
                        )
    return rows


def long_streams(out, workers):
    codecs = ("mp3-cbr-64", "aac-lc-cbr-96", "vorbis-vbr-q3")
    tasks = []
    for panel, path in CATALOGS.items():
        for i, line in enumerate(x for x in path.read_text().splitlines() if x.strip()):
            tasks.append((panel, i, json.loads(line), codecs))
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(_long, tasks):
            rows.extend(r)
    with (out / "long-records.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {}
    for seed in MODELS:
        for b in sorted({r["part"] for r in rows}):
            g = defaultdict(list)
            for r in rows:
                if r["seed"] == seed and r["part"] == b:
                    g[r["source"]].append(
                        [r[f"{m}_window_{k}"] for k in ("bias", "rmse") for m in MODES]
                    )
            m = np.mean([np.mean(v, 0) for v in g.values()], 0)
            lo = b * LONG_BIN_SECONDS
            summary[f"seed{seed}/{lo}-{lo + LONG_BIN_SECONDS}s"] = {
                **{
                    f"{mode}_window_{k}": round(float(v), 3)
                    for (k, mode), v in zip(
                        [(k, mode) for k in ("bias", "rmse") for mode in MODES], m, strict=True
                    )
                },
                "recordings": len(g),
            }
    (out / "long-summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--positions", action="store_true", help="only the position breakdown")
    parser.add_argument("--long", action="store_true", help="only the 64-s stream breakdown")
    a = parser.parse_args()
    if a.positions:
        positions(a.out, a.workers)
        return
    if a.long:
        long_streams(a.out, a.workers)
        return
    a.out.mkdir(parents=True, exist_ok=False)
    tasks = []
    for panel, path in PANELS.items():
        genres = {
            json.loads(line)["audio_sha256"]: json.loads(line)["genre"]
            for line in CATALOGS[panel].read_text().splitlines()
            if line.strip()
        }
        for case in json.loads(path.read_text()):
            if case["role"] == "paired":
                tasks.append((panel, case, genres[case["source"]], not a.no_render))
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(_case, tasks):
            rows.extend(r)
    with (a.out / "records.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {}
    for panel in PANELS:
        for seed in MODELS:
            for mode in MODES:
                for part in ("feature", "rendered"):
                    g = defaultdict(list)
                    for r in rows:
                        if (r["panel"], r["seed"], r["mode"]) == (panel, seed, mode) and r[part]:
                            vals = r[part]
                            if any(v is None for v in vals.values()):
                                continue
                            g[r["source"]].append(list(vals.values()))
                            names = list(vals)
                    if g:
                        mean = np.mean([np.mean(v, 0) for v in g.values()], 0)
                        summary[f"{panel}/seed{seed}/{mode}/{part}"] = {
                            **{k: round(float(x), 3) for k, x in zip(names, mean, strict=True)},
                            "recordings": len(g),
                        }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
