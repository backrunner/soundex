"""P120 development check of treble stereo restoration (exposed panels only).

Proxy renders on the P115/P114 64-s excerpts (already exposed) with the frozen
bounded P115-A seed-1 envelope: envelope only, envelope + stereo (anchor rule)
and envelope + stereo (reference-side oracle, a synthesis ceiling), all through
SmoothKnee as native output, beside the native P74 parent and untreated input.
Scored with the registered stereo/hole rulers and the P107 missing-band rulers,
paired and clean roles. Development evidence only: any candidate must be tested
on a newly reserved panel. SPDX-License-Identifier: Apache-2.0
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation import envelope_fill as ef  # noqa: E402
from evaluation import missing_band, stereo_detail, stereo_fill  # noqa: E402
from evaluation.rust_bridge import read_sxa  # noqa: E402
from models.envelope_predictor import stft_power  # noqa: E402
from scripts import diagnose_carried_p117 as d117  # noqa: E402
from scripts.run_envelope_native_p110 import smooth_knee  # noqa: E402

EVAL_RUN = d117.EVAL_RUN
BEGIN = 89 * 128 - 128
GATE = (0.0, 6.0)
CONTEXT = (256, 32)


def _scores(wave, ref, dry, rate, role):
    s = missing_band.score(wave, ref, dry, rate)
    w = stereo_detail.width_scores(wave, ref, rate)
    h = stereo_detail.hole_scores(wave, ref, dry, rate)
    return {
        "missing_erb_rmse_db": s["missing_erb_rmse_db"],
        "missing_lsd_db": s["missing_lsd_db"],
        "preserved_lsd_db": s["preserved_lsd_db"],
        "width_abs_side_mid_error_db": w["width_abs_side_mid_error_db"],
        "width_abs_coherence_error": w["width_abs_coherence_error"],
        "width_bands": {
            k: (v["side_mid_error_db"], v["coherence_error"]) for k, v in w["bands"].items()
        },
        "hole_fraction": h["hole_fraction"],
        "role": role,
    }


def _case(case):
    torch.set_num_threads(1)
    dry, rate = read_sxa(case["input"])
    ref, _ = read_sxa(case["ref"])
    n = rate * case["seconds"]
    model = d117.load(d117.MODELS["p115A_s1"])
    specs = [
        ef.fill_channel(
            dry[:, c],
            rate,
            "band_deficit",
            model=model,
            gate_db=GATE,
            context=CONTEXT,
            return_spectrum=True,
        )[0]
        for c in range(2)
    ]
    ref_specs = [stft_power(ref[:, c])[1] for c in range(2)]
    variants = {
        "envelope": specs,
        "envelope_stereo": stereo_fill.restore(specs[0], specs[1], rate),
        "envelope_stereo_oracle": stereo_fill.restore(
            specs[0], specs[1], rate, "oracle", ref_specs
        ),
    }
    waves = {
        k: smooth_knee(np.stack([ef.wola(v[c], len(dry)) for c in range(2)], 1))[BEGIN : BEGIN + n]
        for k, v in variants.items()
    }
    waves["untreated"] = dry[BEGIN : BEGIN + n]
    p74, _ = read_sxa(EVAL_RUN / "renders" / case["id"] / "p74" / "output.sxa")
    waves["p74_parent"] = p74[BEGIN + 128 : BEGIN + 128 + n]
    native, _ = read_sxa(EVAL_RUN / "renders" / case["id"] / "p115A_s1_bounded" / "output.sxa")
    target, mask_dry = ref[BEGIN : BEGIN + n], dry[BEGIN : BEGIN + n]
    return {
        "case": case["id"],
        "source": case["source"],
        "codec": case["codec"],
        "role": case["role"],
        "proxy_vs_native_max_abs": float(
            np.max(np.abs(waves["envelope"] - native[BEGIN : BEGIN + n]))
        ),
        "scores": {k: _scores(w, target, mask_dry, rate, case["role"]) for k, w in waves.items()},
    }


METRICS = (
    "width_abs_side_mid_error_db",
    "width_abs_coherence_error",
    "missing_erb_rmse_db",
    "missing_lsd_db",
    "preserved_lsd_db",
    "hole_fraction",
)


def summarize(out):
    from collections import defaultdict

    from scripts.run_long_evaluation_p117 import _contrast

    rows = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
    flat = [
        {
            "case": r["case"],
            "source": r["source"],
            "codec": r["codec"],
            "role": r["role"],
            "path": p,
            "scores": {m: v[m] for m in METRICS},
        }
        for r in rows
        for p, v in r["scores"].items()
    ]
    summary, contrasts = {}, {}
    for role in ("paired", "identity"):
        for codec in ["all", *sorted({r["codec"] for r in flat if r["role"] == role})]:
            sel = [r for r in flat if r["role"] == role and codec in ("all", r["codec"])]
            table = {}
            for p in sorted({r["path"] for r in sel}):
                table[p] = {}
                for m in METRICS:
                    g = defaultdict(list)
                    for r in sel:
                        if r["path"] == p and r["scores"][m] is not None:
                            g[r["source"]].append(r["scores"][m])
                    table[p][m] = (
                        round(float(np.mean([np.mean(v) for v in g.values()])), 4) if g else None
                    )
            summary[f"{role}/{codec}"] = table
            for a_, b_ in (
                ("envelope_stereo", "envelope"),
                ("envelope_stereo_oracle", "envelope"),
                ("envelope_stereo", "p74_parent"),
                ("envelope", "p74_parent"),
            ):
                contrasts[f"{role}/{codec}: {a_} - {b_}"] = _contrast(sel, a_, b_, list(METRICS))
    bands = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["role"] != "paired":
            continue
        for p, v in r["scores"].items():
            for band, (sm, coh) in v["width_bands"].items():
                if sm is not None:
                    bands[f"{r['codec']}/{p}/{band}"]["sm"].append(sm)
                    bands[f"{r['codec']}/{p}/{band}"]["coh"].append(coh)
    summary["paired_bands"] = {
        k: {m: round(float(np.mean(v)), 3) for m, v in d.items()} for k, d in bands.items()
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "contrasts.json").write_text(json.dumps(contrasts, indent=1))
    print(json.dumps({"contrasts": len(contrasts)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--summarize", action="store_true")
    a = parser.parse_args()
    if a.summarize:
        summarize(a.out)
        return
    a.out.mkdir(parents=True, exist_ok=False)
    cases = json.loads((EVAL_RUN / "cases.json").read_text())
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(_case, cases))
    with (a.out / "records.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(
        json.dumps(
            {
                "rows": len(rows),
                "proxy_vs_native_max_abs": max(r["proxy_vs_native_max_abs"] for r in rows),
            }
        )
    )


if __name__ == "__main__":
    main()
