"""Descriptive analysis of the P118 blinded long-excerpt listening ratings.

No analysis rule was registered with the P118 pack, so everything here is
descriptive: one listener, 20 trials, no significance or acceptance claim.
Decodes opaque stimuli with the private key, then reports per-condition means,
within-trial paired differences (bootstrap over trials), hidden-reference and
anchor behaviour, the listener's notes per condition, and each paired listening
difference next to the objective scores of the same case from the frozen
long-excerpt evaluation (whole 64-s excerpt and the listened 16-s part).
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_envelope_p108 as p108  # noqa: E402

PACK = p108.REPO / "data/runs/long-listening-p118-20261129"
EVAL_RUN = p108.REPO / "data/runs/long-evaluation-p117-20261129"
RENDER_PATH = {
    "p74_parent": "p74_parent",
    "envelope_bounded": "p115A_s1_bounded",
    "untreated": "untreated",
}
PAIRS = (
    ("envelope_bounded", "p74_parent"),
    ("envelope_bounded", "untreated"),
    ("p74_parent", "untreated"),
    ("hidden_reference", "envelope_bounded"),
)


def bootstrap(values, seed=118, resamples=4000):
    v = np.asarray(values, float)
    if len(v) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (resamples, len(v)))].mean(1)
    return [round(float(x), 2) for x in np.quantile(means, (0.025, 0.975))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    ratings = json.loads(a.ratings.read_text())
    if ratings["protocol"] != "soundex-p118-blinded-v1":
        raise ValueError("ratings belong to a different pack")
    key = json.loads((PACK / "listening-key.json").read_text())
    reg = json.loads((EVAL_RUN / "registration.json").read_text())
    records = defaultdict(dict)
    for r in p108.jsonl(EVAL_RUN / "records.jsonl"):
        records[r["case"]][r["path"]] = r
    trials = {}
    for opaque, value in ratings["ratings"].items():
        trial, stim = opaque.split("/")
        k = key[trial]
        cond = k["mapping"][stim]
        trials.setdefault(
            trial, {"case": k["case"], "kind": k["kind"], "source": k["source"], "conditions": {}}
        )
        trials[trial]["conditions"][cond] = {
            "similarity": float(value["similarity"]),
            "naturalness": float(value["naturalness"]),
            "observation": value["observation"],
            "notes": value["notes"],
        }
    missing = [
        t for t in key if t not in trials or len(trials[t]["conditions"]) != len(key[t]["mapping"])
    ]
    summary = {
        "listener": ratings["listener"],
        "equipment": ratings["equipment"],
        "environment": ratings["environment"],
        "incomplete_trials": missing,
    }
    for kind in ("compressed", "clean"):
        sel = [t for t in trials.values() if t["kind"] == kind]
        conds = sorted({c for t in sel for c in t["conditions"]})
        summary[f"{kind}/means"] = {
            c: {
                m: round(
                    float(np.mean([t["conditions"][c][m] for t in sel if c in t["conditions"]])), 1
                )
                for m in ("similarity", "naturalness")
            }
            | {
                "no_audible_difference": sum(
                    t["conditions"][c]["observation"] == "no_audible_difference"
                    for t in sel
                    if c in t["conditions"]
                ),
                "trials": sum(c in t["conditions"] for t in sel),
            }
            for c in conds
        }
        for x, y in PAIRS:
            both = [t for t in sel if x in t["conditions"] and y in t["conditions"]]
            if len(both) < 2:
                continue
            for m in ("similarity", "naturalness"):
                d = [t["conditions"][x][m] - t["conditions"][y][m] for t in both]
                summary[f"{kind}/{x} - {y}/{m}"] = {
                    "mean": round(float(np.mean(d)), 2),
                    "ci95_trials": bootstrap(d),
                    "wins_ties_losses": [
                        int(sum(v > 0 for v in d)),
                        int(sum(v == 0 for v in d)),
                        int(sum(v < 0 for v in d)),
                    ],
                }
    # Hidden reference and anchor behaviour (post-screening information, no exclusion applied).
    ref_rank = []
    for t in trials.values():
        sims = {c: v["similarity"] for c, v in t["conditions"].items()}
        ref_rank.append(sorted(sims.values(), reverse=True).index(sims["hidden_reference"]) + 1)
    summary["hidden_reference_rank_by_similarity"] = {
        str(r): ref_rank.count(r) for r in sorted(set(ref_rank))
    }
    summary["anchor_lowest_in_trials"] = sum(
        min(t["conditions"].items(), key=lambda kv: kv[1]["similarity"])[0] == "anchor_3500hz"
        for t in trials.values()
    )
    # Listening differences next to objective scores of the same case.
    rows = []
    for name, t in sorted(trials.items()):
        rec = records[t["case"]]
        work = reg["works"][t["source"]]
        row = {
            "trial": name,
            "case": t["case"],
            "kind": t["kind"],
            "genre": work["genre"],
            "author": work["author"],
        }
        if t["kind"] == "compressed":
            env, p74 = rec[RENDER_PATH["envelope_bounded"]], rec[RENDER_PATH["p74_parent"]]
            row["listen_env_minus_p74_similarity"] = (
                t["conditions"]["envelope_bounded"]["similarity"]
                - t["conditions"]["p74_parent"]["similarity"]
            )
            row["listen_env_minus_p74_naturalness"] = (
                t["conditions"]["envelope_bounded"]["naturalness"]
                - t["conditions"]["p74_parent"]["naturalness"]
            )
            for m in ("missing_erb_rmse_db", "missing_lsd_db", "preserved_lsd_db"):
                a_, b_ = env["scores"].get(m), p74["scores"].get(m)
                row[f"obj_env_minus_p74/{m}"] = (
                    None if a_ is None or b_ is None else round(a_ - b_, 2)
                )
                pa, pb = (
                    env["parts"][2].get(m),
                    p74["parts"][2].get(m),
                )  # Listened window lies in part 3 of 4.
                row[f"obj_part3_env_minus_p74/{m}"] = (
                    None if pa is None or pb is None else round(pa - pb, 2)
                )
        row["notes"] = {
            c: v["notes"] for c, v in t["conditions"].items() if v["notes"] not in ("", "-")
        }
        rows.append(row)
    obj = [
        (r["listen_env_minus_p74_similarity"], r["obj_env_minus_p74/missing_erb_rmse_db"])
        for r in rows
        if r["kind"] == "compressed" and r.get("obj_env_minus_p74/missing_erb_rmse_db") is not None
    ]
    if len(obj) > 2:
        x = np.array(obj)
        summary["corr_listen_similarity_vs_objective_erb_delta"] = round(
            float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]), 3
        )
    (a.out / "analysis.json").write_text(json.dumps({"summary": summary, "trials": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
