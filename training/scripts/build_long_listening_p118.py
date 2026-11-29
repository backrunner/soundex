"""Blinded long-excerpt listening pack for the bounded envelope configuration.

Supersedes the unrated P111 pack, whose candidate is no longer the leading one.
Native renders from the joint P115/P117 evaluation (exposed P115 and P114
panels, 64-s excerpts). Conditions: untreated (compressed trials), the native P74
parent and P115 arm A seed 1 with bounded context 256/32 (the preferred P115
arm; seed 1 by the fixed lowest-registered-seed rule), plus the hidden reference
and a 3.5 kHz anchor. The plan - 16 compressed trials (seeded work order, codecs
cycling), 4 clean-input trials and a fixed 10-s window from seconds-20 to
seconds-10 of each excerpt - is written before any audio, and no case, seed or
window is chosen by score. The answer key stays outside the listener folder.
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.blinded_pack import write_listener_files, write_trial  # noqa: E402
from evaluation.reporting import write_json_report  # noqa: E402
from evaluation.rust_bridge import read_sxa  # noqa: E402
from scripts import run_envelope_p108 as p108  # noqa: E402

SEED = 118
CODECS = ("mp3-cbr-64", "aac-lc-cbr-96", "vorbis-vbr-q3")
COMPRESSED_TRIALS, CLEAN_TRIALS = 16, 4
EVAL_RUN = p108.REPO / "data/runs/long-evaluation-p117-20261129"
CATALOGS = (
    p108.REPO / "data/runs/reserved-panel-p115-20261125/evaluation-catalog.jsonl",
    p108.REPO / "data/runs/reserved-panel-p114-20261124/evaluation-catalog.jsonl",
)
# label -> (render directory name, lag in samples)
NATIVE = {"p74_parent": ("p74", 128), "envelope_bounded": ("p115A_s1_bounded", 0)}
BEGIN = 89 * 128 - 128


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    cases = {c["id"]: c for c in json.loads((EVAL_RUN / "cases.json").read_text())}
    sources = sorted({c["source"] for c in cases.values() if c["role"] == "paired"})
    rng = np.random.default_rng(SEED)
    order = [sources[int(i)] for i in rng.permutation(len(sources))]
    plan = []
    for i, source in enumerate(order[:COMPRESSED_TRIALS]):
        (case,) = [
            c
            for c in cases.values()
            if c["source"] == source and c["codec"] == CODECS[i % len(CODECS)]
        ]
        plan.append({"case": case["id"], "kind": "compressed"})
    for source in [order[int(i)] for i in rng.choice(len(order), CLEAN_TRIALS, replace=False)]:
        (case,) = [c for c in cases.values() if c["source"] == source and c["role"] == "identity"]
        plan.append({"case": case["id"], "kind": "clean"})
    trial_order = [plan[int(i)] for i in rng.permutation(len(plan))]
    write_json_report(
        {
            "study": "p118-long-listening",
            "seed": SEED,
            "supersedes": "data/runs/envelope-listening-p111-20261124-v2 (never rated)",
            "conditions": {"compressed": ["untreated", *NATIVE], "clean": list(NATIVE)},
            "renders": {k: v[0] for k, v in NATIVE.items()},
            "always": ["hidden_reference", "anchor_3500hz"],
            "window": "seconds-20 to seconds-10 of each scored excerpt",
            "trials": trial_order,
            "evaluation_registration_sha256": p108.sha(EVAL_RUN / "registration.json"),
            "note": "Allocation by seeded work order; no case, seed or window chosen by score.",
        },
        a.out / "frozen-plan.json",
    )
    trials, keys = [], {}
    directory = a.out / "listening"
    for item in trial_order:
        case = cases[item["case"]]
        dry, rate = read_sxa(case["input"])
        ref, _ = read_sxa(case["ref"])
        start, n = BEGIN + (case["seconds"] - 20) * rate, 10 * rate
        conditions = {} if item["kind"] == "clean" else {"untreated": dry[start : start + n]}
        for label, (render, lag) in NATIVE.items():
            wave, _ = read_sxa(EVAL_RUN / "renders" / case["id"] / render / "output.sxa")
            conditions[label] = wave[start + lag : start + lag + n]
        trial, key = write_trial(
            directory / f"trial-{len(trials) + 1:02d}",
            ref[start : start + n].astype(np.float32),
            {k: v.astype(np.float32) for k, v in conditions.items()},
            rate,
            rng,
        )
        trials.append(trial)
        keys[trial["id"]] = {
            **key,
            "case": case["id"],
            "kind": item["kind"],
            "source": case["source"],
        }
    write_json_report(keys, a.out / "listening-key.json")
    used = {cases[t["case"]]["source"] for t in trial_order}
    credits = [r for path in CATALOGS for r in p108.jsonl(path) if r["audio_sha256"] in used]
    write_listener_files(directory, trials, credits, "soundex-p118-blinded-v1")
    print(json.dumps({"trials": len(trials), "pack": str(directory / "index.html")}))


if __name__ == "__main__":
    main()
