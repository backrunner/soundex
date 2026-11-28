"""P116 diagnosis: does per-frame L1 supervision explain the envelope level bias?

Zero-training check on the P113 TRAIN-side validation split only (library
validation works; no reserved panel). The P113 objective is L1 in dB per 128-hop
frame, i.e. a conditional *median* of per-frame log band power. The P107 ruler
integrates power over 2048-sample Hann windows (hop 512, 16 x 128-hop frames)
and takes RMS in dB. If per-frame log power fluctuates within a window (codec
noise, transients), the sum of per-frame medians underestimates the window
power. This script compares per-frame and window-integrated errors of the
preserved P113 endpoints in the bands the codec removed. Diagnostic only: no
candidate, threshold or improvement claim. SPDX-License-Identifier: Apache-2.0
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.envelope_predictor import ACTIVE, EnvelopePredictor  # noqa: E402
from scripts import run_envelope_p109 as p109  # noqa: E402

REPO = ROOT.parent
P113 = REPO / "data/runs/envelope-scale-p113-20261124"
MODELS = {
    seed: REPO / f"data/preserved/p113-envelope-scale/p113-deficit-id25-{seed}.pth"
    for seed in (1, 2)
}
WARMUP = 32
WINDOW = 16  # 2048 / 128: one P107 analysis window in 128-hop frames.
STRIDE = 4  # 512 / 128: the P107 analysis hop.
MISSING_DB = -10.0  # P107 mask threshold, applied to the per-band median input/reference ratio.


def window_weights():
    """Hann(2048)^2 sampled at the centres of the 16 contained 128-hop frames, sum 1."""
    centres = (np.arange(WINDOW) + 0.5) / WINDOW
    w = np.square(np.sin(np.pi * centres))
    return w / w.sum()


def segment_stats(pred, target, level):
    """pred/target/level: [frames, bands] log10 power. Returns per-frame and window errors (dB)
    over bands the codec removed (median input/reference ratio below -10 dB)."""
    p, t, lv = pred[WARMUP:], target[WARMUP:], level[WARMUP:]
    # level - deficit = -log10(1 - input/reference); below log10(1/0.9) means input < -10 dB.
    ratio_ok = np.median(lv - t, 0) < -math.log10(1 - 10 ** (MISSING_DB / 10))
    active = lv > math.log10(ACTIVE)
    missing = ratio_ok & (active.mean(0) > 0.5)
    if not missing.any():
        return None
    frame = 10 * (p - t)[:, missing][active[:, missing]]
    w = window_weights()
    starts = range(0, len(p) - WINDOW + 1, STRIDE)
    wp = np.stack([w @ 10 ** p[s : s + WINDOW, missing] for s in starts])
    wt = np.stack([w @ 10 ** t[s : s + WINDOW, missing] for s in starts])
    on = wt > ACTIVE
    win = 10 * np.log10(wp[on] / wt[on])
    # Jensen gap of the reference: dB of the window mean minus the window mean of per-frame dB.
    mean_db = np.stack([w @ (10 * t[s : s + WINDOW, missing]) for s in starts])
    gap = 10 * np.log10(wt[on]) - mean_db[on]
    # Within-window spread of the reference per-frame dB (weighted std).
    spread = np.stack(
        [
            np.sqrt(
                w
                @ np.square(
                    10 * t[s : s + WINDOW, missing] - (w @ (10 * t[s : s + WINDOW, missing]))
                )
            )
            for s in starts
        ]
    )[on]
    return {
        "frame_bias": float(frame.mean()),
        "frame_median": float(np.median(frame)),
        "frame_rmse": float(np.sqrt(np.mean(np.square(frame)))),
        "window_bias": float(win.mean()),
        "window_rmse": float(np.sqrt(np.mean(np.square(win)))),
        "reference_jensen_gap_db": float(gap.mean()),
        "reference_within_window_std_db": float(spread.mean()),
        "missing_bands": int(missing.sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    val = p109._load(P113 / "cache", "validation")
    rows = json.loads((P113 / "cache/validation-count.json").read_text())["rows"]
    genres = json.loads((P113 / "registration.json").read_text())["genres"]
    records = []
    for seed, path in MODELS.items():
        state = torch.load(path, map_location="cpu", weights_only=False)
        model = EnvelopePredictor("band", state["config"]["hidden"], state["config"]["layers"])
        model.load_state_dict(state["model"])
        model.eval()
        rng = np.random.default_rng(0)
        with torch.no_grad():
            for start in range(0, len(val["xd"]), 256):
                idx = np.arange(start, min(start + 256, len(val["xd"])))
                x, t, _a, r = p109._batch(val, idx, "deficit", 0.0, 0.0, rng)
                y, _ = model(x)
                pred = (y + r[..., None]).double().numpy()
                level = np.asarray(val["level"][idx], np.float64)
                for k, i in enumerate(idx):
                    s = segment_stats(pred[k], t[k].double().numpy(), level[k])
                    if s is not None:
                        records.append(
                            {
                                "seed": seed,
                                "segment": int(i),
                                "row": rows[i],
                                "genre": genres.get(rows[i], "unlabeled"),
                                **s,
                            }
                        )
    with (a.out / "records.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    keys = [k for k in records[0] if k not in ("seed", "segment", "row", "genre", "missing_bands")]
    summary = {}
    for seed in MODELS:
        for group in ["all", *sorted({r["genre"] for r in records})]:
            by_row = defaultdict(list)
            for r in records:
                if r["seed"] == seed and group in ("all", r["genre"]):
                    by_row[r["row"]].append([r[k] for k in keys])
            if by_row:
                m = np.mean([np.mean(v, 0) for v in by_row.values()], 0)
                summary[f"seed{seed}/{group}"] = {
                    **{k: round(float(x), 3) for k, x in zip(keys, m, strict=True)},
                    "rows": len(by_row),
                }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k.endswith("/all")}, indent=1))


if __name__ == "__main__":
    main()
