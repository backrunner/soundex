"""P120 diagnosis: stereo width and retained-band detail, reference versus renders.

The listener's recurring descriptions were "space feeling narrow" and "less
details". This zero-training check measures, on the already-scored 64-s P115/P114
excerpts (exposed panels), what codecs remove beyond missing-band energy and
whether either system restores it:

* stereo width per band: side/mid energy ratio (dB) and inter-channel coherence
  (magnitude of the time-averaged cross-spectrum, 8-frame blocks of a 2048/512 STFT);
* retained-band detail: fraction of time-frequency cells between 4 kHz and the
  P107 missing-region start that are more than 10 dB below the reference, and
  their mean shortfall.

Paths: reference, untreated, native P74 parent, bounded P115 arm A seed 1.
Diagnostic only: no candidate, threshold or improvement claim.
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation import missing_band as mb  # noqa: E402
from evaluation.rust_bridge import read_sxa  # noqa: E402

REPO = ROOT.parent
EVAL_RUN = REPO / "data/runs/long-evaluation-p117-20261129"
BEGIN = 89 * 128 - 128
BANDS = (
    (1000, 2000),
    (2000, 4000),
    (4000, 8000),
    (8000, 11000),
    (11000, 14000),
    (14000, 17000),
    (17000, 20000),
)
BLOCK = 8
HOLE_DB = 10.0


def stereo(x, hz):
    """Per band: side/mid ratio (dB) and coherence of a [channel, frame, bin] spectrum."""
    mid, side = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2
    out = {}
    blocks = x.shape[1] // BLOCK
    for lo, hi in BANDS:
        sel = (hz >= lo) & (hz < hi)
        em, es = np.sum(np.abs(mid[:, sel]) ** 2), np.sum(np.abs(side[:, sel]) ** 2)
        left = x[0][: blocks * BLOCK, sel].reshape(blocks, BLOCK, -1)
        right = x[1][: blocks * BLOCK, sel].reshape(blocks, BLOCK, -1)
        cross = np.abs((left * right.conj()).sum(1))
        power = np.sqrt((np.abs(left) ** 2).sum(1) * (np.abs(right) ** 2).sum(1))
        weight = power.sum()
        coh = float(cross.sum() / weight) if weight > 1e-20 else None
        out[f"{lo // 1000}-{hi // 1000}k"] = {
            "side_mid_db": float(10 * np.log10((es + 1e-30) / (em + 1e-30)))
            if em > 1e-20
            else None,
            "coherence": coh,
        }
    return out


def _case(case):
    dry, rate = read_sxa(case["input"])
    ref, _ = read_sxa(case["ref"])
    n = rate * case["seconds"]
    waves = {"reference": ref[BEGIN : BEGIN + n], "untreated": dry[BEGIN : BEGIN + n]}
    p74, _ = read_sxa(EVAL_RUN / "renders" / case["id"] / "p74" / "output.sxa")
    waves["p74_parent"] = p74[BEGIN + 128 : BEGIN + 128 + n]
    env, _ = read_sxa(EVAL_RUN / "renders" / case["id"] / "p115A_s1_bounded" / "output.sxa")
    waves["envelope_bounded"] = env[BEGIN : BEGIN + n]
    spectra = {}
    for k, w in waves.items():
        spectra[k], hz = mb.calibrated_stft(w, rate)
    pr = np.abs(spectra["reference"]) ** 2
    mask = mb.missing_mask(np.abs(spectra["untreated"]) ** 2, pr, hz)
    out = {"case": case["id"], "source": case["source"], "codec": case["codec"], "paths": {}}
    for k, x in spectra.items():
        entry = {"stereo": stereo(x, hz)}
        p = np.abs(x) ** 2
        holes, shortfall = [], []
        for ch in range(2):
            idx = np.nonzero(mask[ch])[0]
            stop = idx[0] if len(idx) else len(hz)
            keep = (hz >= 4000) & (np.arange(len(hz)) < stop)
            active = pr[ch][:, keep] > 1e-10
            d = 10 * np.log10((p[ch][:, keep] + 1e-13) / (pr[ch][:, keep] + 1e-13))[active]
            if d.size:
                holes.append(float(np.mean(d < -HOLE_DB)))
                shortfall.append(float(-d[d < -HOLE_DB].mean()) if (d < -HOLE_DB).any() else 0.0)
        entry["retained_hole_fraction"] = float(np.mean(holes)) if holes else None
        entry["retained_hole_shortfall_db"] = float(np.mean(shortfall)) if shortfall else None
        out["paths"][k] = entry
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    cases = [c for c in json.loads((EVAL_RUN / "cases.json").read_text()) if c["role"] == "paired"]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(_case, cases))
    with (a.out / "records.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    paths = ("reference", "untreated", "p74_parent", "envelope_bounded")
    summary = {}
    for codec in ["all", *sorted({r["codec"] for r in rows})]:
        sel = [r for r in rows if codec in ("all", r["codec"])]
        table = {}
        for p in paths:
            entry = {}
            for band in [f"{lo // 1000}-{hi // 1000}k" for lo, hi in BANDS]:
                for m in ("side_mid_db", "coherence"):
                    g = defaultdict(list)
                    for r in sel:
                        v = r["paths"][p]["stereo"][band][m]
                        if v is not None:
                            g[r["source"]].append(v)
                    entry[f"{band}/{m}"] = (
                        round(float(np.mean([np.mean(v) for v in g.values()])), 3) if g else None
                    )
            for m in ("retained_hole_fraction", "retained_hole_shortfall_db"):
                g = defaultdict(list)
                for r in sel:
                    v = r["paths"][p][m]
                    if v is not None:
                        g[r["source"]].append(v)
                entry[m] = round(float(np.mean([np.mean(v) for v in g.values()])), 4) if g else None
            table[p] = entry
        summary[codec] = table
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"rows": len(rows)}))


if __name__ == "__main__":
    main()
