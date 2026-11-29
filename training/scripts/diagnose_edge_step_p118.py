"""P118 diagnosis: does the reference's spectral edge step explain the envelope tail?

Hypothesis from `diagnose_panel_tail_p118.py`: the worst source-disjoint
recordings carry strong high-band content that continues past the codec cutoff,
whereas typical training material falls steeply there, so the learned prior
under-fills them. Zero-training test on identical 256-FFT half-ERB features for
both populations:

* edge step: reference band power density (per bin) in the first two missing
  half-ERB bands minus the last two retained bands, in dB (median over active
  frames), where the missing start is the lowest band whose median
  input/reference ratio is below -10 dB;
* model bias: missing-band window bias of a frozen model (bounded 256/32).

Populations: TRAIN sequences of the P117 cache (low-bitrate codecs) and the
paired P115/P114 panel excerpts (exposed). Diagnostic only: no candidate,
threshold or improvement claim. SPDX-License-Identifier: Apache-2.0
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

from evaluation.rust_bridge import read_sxa  # noqa: E402
from models.envelope_predictor import (  # noqa: E402
    ACTIVE,
    LOG_FLOOR,
    band_matrix,
    features,
    stft_power,
)
from scripts import diagnose_carried_p117 as d117  # noqa: E402
from scripts import run_envelope_carried_p117 as p117  # noqa: E402
from scripts.run_envelope_p109 import DEFICIT_FLOOR_REL  # noqa: E402

MODEL = d117.MODELS["p115A_s1"]
WARMUP = 32
EDGE = 2  # Bands on each side of the missing start.


def edge_step(level, target, rate, input_level=None):
    """Median edge step (dB), missing-start band index and, if `input_level` (degraded band
    log10 power) is given, the observable input slope: density of the last retained band
    minus the band three below it (dB), median over active frames."""
    lv, t = level[WARMUP:], target[WARMUP:]
    active = lv > math.log10(ACTIVE)
    missing = (np.median(lv - t, 0) < -math.log10(1 - 10 ** (d117.MISSING_DB / 10))) & (
        active.mean(0) > 0.5
    )
    idx = np.nonzero(missing)[0]
    if not len(idx) or idx[0] < EDGE or idx[0] + EDGE > lv.shape[1]:
        return None
    start = int(idx[0])
    bins = band_matrix(rate).sum(0)
    density = lv - np.log10(np.maximum(bins, 1))[None]
    above = density[:, start : start + EDGE].mean(1)
    below = density[:, start - EDGE : start].mean(1)
    on = active[:, start - EDGE : start + EDGE].all(1)
    if not on.any():
        return None
    slope = None
    if input_level is not None and start >= 4:
        dens = input_level[WARMUP:] - np.log10(np.maximum(bins, 1))[None]
        slope = float(np.median(10 * (dens[:, start - 1] - dens[:, start - 4])[on]))
    return float(np.median(10 * (above - below)[on])), start, slope


def _cache(index):
    torch.set_num_threads(1)
    data, seqs = p117._load(p117.REPO / "data/runs/envelope-carried-p117-20261129/cache", "train")
    s = seqs[index]
    rows = np.arange(s["start"], s["start"] + s["frames"])[None]
    x, t, _a, r = p117._assemble(data, rows, np.array([False]), np.array([0.0]))
    level = np.asarray(data["level"][rows[0]], np.float64)
    target = t[0].double().numpy()
    seen = 10 ** (x[0, :, :129].double().numpy() + r[0].double().numpy()[:, None])
    e = edge_step(level, target, s["rate"], np.log10(seen @ band_matrix(s["rate"]) + LOG_FLOOR))
    if e is None:
        return None
    pred = d117._predict(d117.load(MODEL), x[0].numpy(), "bounded") + r[0].double().numpy()[:, None]
    stats = d117.missing_stats(pred, target, level)
    return {
        "set": "train",
        "item": s["work"],
        "codec": s["codec"],
        "edge_db": e[0],
        "start_band": e[1],
        "input_slope_db": e[2],
        **(stats or {}),
    }


def _panel(case):
    torch.set_num_threads(1)
    dry, rate = read_sxa(case["input"])
    ref, _ = read_sxa(case["ref"])
    m = band_matrix(rate)
    model = d117.load(MODEL)
    out = []
    for c in range(dry.shape[1]):
        pd, pr = stft_power(dry[:, c])[0], stft_power(ref[:, c])[0]
        er, ed = pr @ m, pd @ m
        level = np.log10(er + LOG_FLOOR)
        target = np.log10(np.maximum(er - ed, DEFICIT_FLOOR_REL * er) + LOG_FLOOR)
        e = edge_step(level, target, rate, np.log10(ed + LOG_FLOOR))
        if e is None:
            continue
        x, lv = features(pd, rate)
        pred = d117._predict(model, x.astype(np.float32), "bounded") + lv[:, None]
        stats = d117.missing_stats(pred, target, level)
        out.append(
            {
                "set": f"panel_{case['panel']}",
                "item": case["source"],
                "codec": case["codec"],
                "edge_db": e[0],
                "start_band": e[1],
                "input_slope_db": e[2],
                **(stats or {}),
            }
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    _, seqs = p117._load(p117.REPO / "data/runs/envelope-carried-p117-20261129/cache", "train")
    low = [i for i, s in enumerate(seqs) if s["codec"] in d117.LOW_CODECS]
    rng = np.random.default_rng(118)
    picks = sorted(int(i) for i in rng.choice(low, min(300, len(low)), replace=False))
    cases = [
        c for c in json.loads((d117.EVAL_RUN / "cases.json").read_text()) if c["role"] == "paired"
    ]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        rows += [r for r in pool.map(_cache, picks) if r]
        for r in pool.map(_panel, cases):
            rows += r
    rows = [r for r in rows if "window_bias" in r]
    with (a.out / "records.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {}
    # Observable-cue test: fit edge ~ a + b * input slope on TRAIN items only, apply everywhere.
    tr = np.array(
        [
            [r["input_slope_db"], r["edge_db"]]
            for r in rows
            if r["set"] == "train" and r["input_slope_db"] is not None
        ]
    )
    fit = np.polyfit(tr[:, 0], tr[:, 1], 1)
    summary["train_fit_edge_on_input_slope"] = {
        "slope": round(float(fit[0]), 3),
        "intercept": round(float(fit[1]), 3),
    }
    for group in ("train", "panel_p115", "panel_p114"):
        v = np.array(
            [
                [r["input_slope_db"], r["edge_db"]]
                for r in rows
                if r["set"] == group and r["input_slope_db"] is not None
            ]
        )
        resid = v[:, 1] - np.polyval(fit, v[:, 0])
        summary[f"{group}/input_slope_cue"] = {
            "corr_edge_vs_input_slope": round(float(np.corrcoef(v[:, 0], v[:, 1])[0, 1]), 3),
            "edge_sd": round(float(v[:, 1].std()), 2),
            "residual_sd_with_train_fit": round(float(resid.std()), 2),
        }
    for group in ("train", "panel_p115", "panel_p114"):
        g = defaultdict(list)
        for r in rows:
            if r["set"] == group:
                g[r["item"]].append([r["edge_db"], r["window_bias"], r["window_rmse"]])
        v = np.array([np.mean(x, 0) for x in g.values()])
        summary[group] = {
            "items": len(v),
            "edge_db_pct10_50_90": np.percentile(v[:, 0], [10, 50, 90]).round(2).tolist(),
            "bias_median": round(float(np.median(v[:, 1])), 2),
            "rmse_median": round(float(np.median(v[:, 2])), 2),
            "corr_edge_vs_bias": round(float(np.corrcoef(v[:, 0], v[:, 1])[0, 1]), 3),
            "slope_bias_per_edge_db": round(float(np.polyfit(v[:, 0], v[:, 1], 1)[0]), 3),
        }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
