"""P118 diagnosis: what drives the cross-source tail of envelope error?

The frozen envelope models are about 2-3 dB worse on source-disjoint panels than
on TRAIN-side validation, and the excess sits in a tail of recordings with large
negative bias (`diagnose_carried_p117.py`). This zero-training check uses the
already-scored P115/P114 long-excerpt renders (exposed panels) of one frozen
path and relates each recording's ERB RMS to calibrated absolute levels: the
reference missing-band RMS in dBFS (PCM mean square, P107 calibration), the
rendered missing-band RMS, the missing band relative to the whole spectrum, and
where the missing region starts. Diagnostic only: no candidate, threshold or
improvement claim. SPDX-License-Identifier: Apache-2.0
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


def _case(task):
    case, path = task
    dry, rate = read_sxa(case["input"])
    ref, _ = read_sxa(case["ref"])
    n = rate * case["seconds"]
    d, r = dry[BEGIN : BEGIN + n], ref[BEGIN : BEGIN + n]
    w, _ = read_sxa(EVAL_RUN / "renders" / case["id"] / path / "output.sxa")
    w = w[BEGIN : BEGIN + n]
    xd, hz = mb.calibrated_stft(d, rate)
    xr, _ = mb.calibrated_stft(r, rate)
    xw, _ = mb.calibrated_stft(w, rate)
    pd, pr, pw = (np.square(np.abs(x)) for x in (xd, xr, xw))
    mask = mb.missing_mask(pd, pr, hz)
    channels = []
    for ch in range(len(mask)):
        if not mask[ch].any():
            continue
        er = pr[ch][:, mask[ch]].sum(-1)
        ew = pw[ch][:, mask[ch]].sum(-1)
        ea = pr[ch].sum(-1)
        active = er > mb.ACTIVE_FRAME_MS
        if active.any():
            channels.append(
                [
                    10 * np.log10(er[active].mean()),
                    10 * np.log10(ew[active].mean() + 1e-30),
                    10 * np.log10(er[active].mean() / ea[active].mean()),
                    float(hz[mask[ch]].min()),
                ]
            )
    s = mb.score(w, r, d, rate)
    return {
        "case": case["id"],
        "source": case["source"],
        "codec": case["codec"],
        "panel": case["panel"],
        "erb_rmse": s["missing_erb_rmse_db"],
        "erb_bias": s["missing_erb_bias_db"],
        "levels": np.mean(channels, 0).tolist() if channels else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--path", default="p115A_s1_bounded")
    parser.add_argument("--workers", type=int, default=14)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    works = json.loads((EVAL_RUN / "registration.json").read_text())["works"]
    cases = [c for c in json.loads((EVAL_RUN / "cases.json").read_text()) if c["role"] == "paired"]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(_case, [(c, a.path) for c in cases]))
    with (a.out / "records.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    g = defaultdict(list)
    for r in rows:
        if r["levels"] is not None and r["erb_rmse"] is not None:
            g[r["source"]].append([*r["levels"], r["erb_rmse"], r["erb_bias"]])
    table = []
    for k, v in g.items():
        m = np.mean(v, 0)
        table.append(
            {
                "source": k,
                "genre": works[k]["genre"],
                "author": works[k]["author"],
                "panel": works[k]["panel"],
                "ref_missing_dbfs": float(m[0]),
                "render_missing_dbfs": float(m[1]),
                "missing_rel_total_db": float(m[2]),
                "mask_start_hz": float(m[3]),
                "erb_rmse": float(m[4]),
                "erb_bias": float(m[5]),
            }
        )
    table.sort(key=lambda t: -t["erb_rmse"])
    arr = np.array(
        [
            [t["erb_rmse"], t["ref_missing_dbfs"], t["missing_rel_total_db"], t["mask_start_hz"]]
            for t in table
        ]
    )
    summary = {
        "path": a.path,
        "recordings": len(table),
        "corr_erb_vs_ref_missing_dbfs": float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1]),
        "corr_erb_vs_missing_rel_total": float(np.corrcoef(arr[:, 0], arr[:, 2])[0, 1]),
        "corr_erb_vs_mask_start": float(np.corrcoef(arr[:, 0], arr[:, 3])[0, 1]),
        "table": table,
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("ERB   bias  | ref dBFS render dBFS rel-total dB start Hz | genre author")
    for t in table:
        print(
            f"{t['erb_rmse']:5.1f} {t['erb_bias']:+6.1f} | {t['ref_missing_dbfs']:7.1f} {t['render_missing_dbfs']:7.1f}"
            f" {t['missing_rel_total_db']:7.1f} {t['mask_start_hz']:7.0f} | {t['genre']:10s} {t['author'][:26]}"
        )
    print({k: round(v, 2) for k, v in summary.items() if k.startswith("corr")})


if __name__ == "__main__":
    main()
