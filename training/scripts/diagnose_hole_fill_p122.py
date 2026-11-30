"""P122 development check of retained-band hole filling (exposed panels only).

Proxy renders on the P115/P114 64-s excerpts with the frozen bounded P115-A
seed-1 envelope: envelope only versus envelope + hole filling (zero training),
through SmoothKnee, scored with the registered hole/stereo rulers and the P107
rulers, paired and clean roles. Development evidence only.
SPDX-License-Identifier: Apache-2.0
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
from evaluation import hole_fill  # noqa: E402
from evaluation.rust_bridge import read_sxa  # noqa: E402
from models.envelope_predictor import FFT_SIZE, HOP, stft_power  # noqa: E402
from scripts import diagnose_carried_p117 as d117  # noqa: E402
from scripts import diagnose_stereo_fill_p120 as d120  # noqa: E402
from scripts.run_envelope_native_p110 import smooth_knee  # noqa: E402

BEGIN, GATE, CONTEXT = d120.BEGIN, d120.GATE, d120.CONTEXT


def _case(case):
    torch.set_num_threads(1)
    dry, rate = read_sxa(case["input"])
    ref, _ = read_sxa(case["ref"])
    n = rate * case["seconds"]
    model = d117.load(d117.MODELS["p115A_s1"])
    env, holes = [], []
    for c in range(2):
        pcm = dry[:, c].astype(np.float64)
        power, spec = stft_power(pcm)
        padded = np.concatenate(
            [np.zeros(FFT_SIZE - HOP), pcm, np.zeros(len(spec) * HOP - len(pcm))]
        )
        frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::HOP][: len(spec)]
        bw, needs = ef.detector(spec, frames, rate)
        target = ef.predict_bounded(model, power, rate, *CONTEXT)
        out = ef.fill_channel(
            pcm,
            rate,
            "band_deficit",
            model=model,
            gate_db=GATE,
            context=CONTEXT,
            return_spectrum=True,
        )[0]
        env.append(out)
        holes.append(hole_fill.fill(out, power, target, needs, bw, rate, channel=c))
    waves = {
        "envelope": env,
        "envelope_holes": holes,
    }
    waves = {
        k: smooth_knee(np.stack([ef.wola(v[c], len(dry)) for c in range(2)], 1))[BEGIN : BEGIN + n]
        for k, v in waves.items()
    }
    waves["untreated"] = dry[BEGIN : BEGIN + n]
    target_ref, mask_dry = ref[BEGIN : BEGIN + n], dry[BEGIN : BEGIN + n]
    return {
        "case": case["id"],
        "source": case["source"],
        "codec": case["codec"],
        "role": case["role"],
        "scores": {
            k: d120._scores(w, target_ref, mask_dry, rate, case["role"]) for k, w in waves.items()
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--summarize", action="store_true")
    a = parser.parse_args()
    if not a.summarize:
        a.out.mkdir(parents=True, exist_ok=False)
        cases = json.loads((d120.EVAL_RUN / "cases.json").read_text())
        with ProcessPoolExecutor(a.workers) as pool:
            rows = list(pool.map(_case, cases))
        with (a.out / "records.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    # Reuse the P120 summary (contrasts written for the variants present).
    from collections import defaultdict

    from scripts.run_long_evaluation_p117 import _contrast

    rows = [json.loads(line) for line in (a.out / "records.jsonl").read_text().splitlines()]
    flat = [
        {
            "case": r["case"],
            "source": r["source"],
            "codec": r["codec"],
            "role": r["role"],
            "path": p,
            "scores": {m: v[m] for m in d120.METRICS},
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
                g = {m: defaultdict(list) for m in d120.METRICS}
                for r in sel:
                    if r["path"] == p:
                        for m in d120.METRICS:
                            if r["scores"][m] is not None:
                                g[m][r["source"]].append(r["scores"][m])
                table[p] = {
                    m: (
                        round(float(np.mean([np.mean(v) for v in g[m].values()])), 4)
                        if g[m]
                        else None
                    )
                    for m in d120.METRICS
                }
            summary[f"{role}/{codec}"] = table
            contrasts[f"{role}/{codec}: envelope_holes - envelope"] = _contrast(
                sel, "envelope_holes", "envelope", list(d120.METRICS)
            )
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    (a.out / "contrasts.json").write_text(json.dumps(contrasts, indent=1))
    print(json.dumps({"rows": len(rows)}))


if __name__ == "__main__":
    main()
