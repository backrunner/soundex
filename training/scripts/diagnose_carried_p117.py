"""P117 follow-up: overfitting of long context, or a validation-ruler blind spot?

On the fresh P115/P114 panels the carried-state model was 1.1-1.6 dB worse
streamed than bounded, while its TRAIN-side validation (all-band level L1 over
30-s streams) showed the opposite. This zero-training diagnostic scores the
frozen P117 endpoints (and P115 arm A, trained on short segments) streaming and
bounded on three sets with one feature-domain ruler:

* ``train``: 96 TRAIN sequences of the P117 cache (works seen in training);
* ``validation``: the 32 held-out validation sequences;
* ``panel``: the paired 64-s excerpts of the (now exposed) P115 and P114 panels.

Ruler: missing-band window error (16-frame Hann^2 windows, hop 4, bands whose
median input/reference ratio is below -10 dB), as `diagnose_stream_p116`, next
to the old all-band level L1. Degraded input only. Diagnostic: no candidate,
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
    EnvelopePredictor,
    band_matrix,
    features,
    stft_power,
)
from scripts import run_envelope_carried_p117 as p117  # noqa: E402
from scripts.diagnose_window_bias_p116 import (  # noqa: E402
    MISSING_DB,
    STRIDE,
    WINDOW,
    window_weights,
)
from scripts.run_envelope_p109 import DEFICIT_FLOOR_REL  # noqa: E402

REPO = ROOT.parent
P115_RUN = p117.P115_RUN
P117_RUN = REPO / "data/runs/envelope-carried-p117-20261129"
EVAL_RUN = REPO / "data/runs/long-evaluation-p117-20261129"
LOW_CODECS = ("mp3-cbr-64", "aac-lc-cbr-96", "vorbis-vbr-q3")
WARMUP = 32
MODELS = {
    **{
        f"p117{arm}_s{s}": P117_RUN / f"training/{arm}-{s}/endpoint.pth"
        for arm in ("carried", "restart")
        for s in (1, 2)
    },
    **{f"p115A_s{s}": P115_RUN / f"training/A-{s}/endpoint.pth" for s in (1, 2)},
}


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    hidden = state.get("hidden") or state["config"]["hidden"]
    model = EnvelopePredictor("band", hidden, state["config"]["layers"])
    model.load_state_dict(state["model"])
    return model.eval()


def missing_stats(pred, target, level):
    """Missing-band window bias/RMS (dB) and all-band level L1 after warmup; None if no band."""
    p, t, lv = pred[WARMUP:], target[WARMUP:], level[WARMUP:]
    active = lv > math.log10(ACTIVE)
    l1 = float(np.abs(10 * (p - t))[active].mean()) if active.any() else None
    missing = (np.median(lv - t, 0) < -math.log10(1 - 10 ** (MISSING_DB / 10))) & (
        active.mean(0) > 0.5
    )
    if not missing.any() or len(p) < WINDOW:
        return None
    w = window_weights()
    starts = range(0, len(p) - WINDOW + 1, STRIDE)
    wp = np.stack([w @ 10 ** p[s : s + WINDOW, missing] for s in starts])
    wt = np.stack([w @ 10 ** t[s : s + WINDOW, missing] for s in starts])
    on = wt > ACTIVE
    err = 10 * np.log10(wp[on] / wt[on])
    return {
        "window_bias": float(err.mean()),
        "window_rmse": float(np.sqrt(np.mean(np.square(err)))),
        "allband_l1": l1,
        "missing_bands": int(missing.sum()),
    }


def _predict(model, x, mode):
    """x: [frames, 131] relative features -> relative outputs, streaming or bounded 256/32."""
    if mode == "bounded":
        return p117._bounded(model, x, *p117.CONFIG["context"]).astype(np.float64)
    with torch.no_grad():
        return model(torch.as_tensor(x[None], dtype=torch.float32))[0][0].double().numpy()


def _cache_task(task):
    split, index = task
    torch.set_num_threads(1)
    data, seqs = p117._load(P117_RUN / "cache", split)
    s = seqs[index]
    rows = np.arange(s["start"], s["start"] + s["frames"])[None]
    x, t, _a, r = p117._assemble(data, rows, np.array([False]), np.array([0.0]))
    x, t, ref = x[0].numpy(), t[0].double().numpy(), r[0].double().numpy()
    level = np.asarray(data["level"][rows[0]], np.float64)
    out = []
    for label, path in MODELS.items():
        model = load(path)
        for mode in ("stream", "bounded"):
            stats = missing_stats(_predict(model, x, mode) + ref[:, None], t, level)
            if stats:
                out.append(
                    {
                        "set": split if split == "validation" else "train",
                        "item": s["work"],
                        "codec": s["codec"],
                        "path": label,
                        "mode": mode,
                        **stats,
                    }
                )
    return out


def _panel_task(case):
    torch.set_num_threads(1)
    dry, rate = read_sxa(case["input"])
    ref, _ = read_sxa(case["ref"])
    m = band_matrix(rate)
    out = []
    models = {label: load(path) for label, path in MODELS.items()}
    for c in range(dry.shape[1]):
        pd, pr = stft_power(dry[:, c])[0], stft_power(ref[:, c])[0]
        x, lv = features(pd, rate)
        er, ed = pr @ m, pd @ m
        level = np.log10(er + LOG_FLOOR)
        target = np.log10(np.maximum(er - ed, DEFICIT_FLOOR_REL * er) + LOG_FLOOR)
        for label, model in models.items():
            for mode in ("stream", "bounded"):
                stats = missing_stats(
                    _predict(model, x.astype(np.float32), mode) + lv[:, None], target, level
                )
                if stats:
                    out.append(
                        {
                            "set": f"panel_{case['panel']}",
                            "item": case["source"],
                            "codec": case["codec"],
                            "path": label,
                            "mode": mode,
                            **stats,
                        }
                    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    _, train = p117._load(P117_RUN / "cache", "train")
    _, val = p117._load(P117_RUN / "cache", "validation")
    rng = np.random.default_rng(117)
    tasks = [("train", int(i)) for i in rng.choice(len(train), 96, replace=False)]
    tasks += [("validation", i) for i in range(len(val))]
    cases = [c for c in json.loads((EVAL_RUN / "cases.json").read_text()) if c["role"] == "paired"]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(_cache_task, tasks):
            rows.extend(r)
        for r in pool.map(_panel_task, cases):
            rows.extend(r)
    with (a.out / "records.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {}
    for subset in ("all", "low"):
        for group in sorted({r["set"] for r in rows}):
            for label in MODELS:
                for mode in ("stream", "bounded"):
                    g = defaultdict(list)
                    for r in rows:
                        if (r["set"], r["path"], r["mode"]) == (group, label, mode) and (
                            subset == "all" or r["codec"] in LOW_CODECS
                        ):
                            g[r["item"]].append(
                                [r["window_rmse"], r["window_bias"], r["allband_l1"]]
                            )
                    if g:
                        m = np.mean([np.mean(v, 0) for v in g.values()], 0)
                        summary[f"{subset}/{group}/{label}/{mode}"] = {
                            "window_rmse": round(float(m[0]), 3),
                            "window_bias": round(float(m[1]), 3),
                            "allband_l1": round(float(m[2]), 3),
                            "items": len(g),
                        }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"rows": len(rows)}))


if __name__ == "__main__":
    main()
