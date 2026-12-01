"""Prepare the balanced, blinded P85 listening subset after endpoint freeze."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from evaluation.longform_listening import write_listener_files, write_trial
from evaluation.longform_review import aligned_output
from evaluation.rust_bridge import read_sxa
from scripts.review_schedule_replication import select_cases
from scripts.run_consistency_followup import read, registered
from scripts.run_longform_review import checked_receipt, receipt


def prepare(run, output):
    checked_receipt(run / "complete.json")
    c = read(run / "registration.json")
    cases = [
        r
        for r in select_cases(read(run / "cases.json"), c["sources"])
        if r["codec"] == "mp3-cbr-64"
    ]
    pairs = list(itertools.product(sorted(c["schedules"]), sorted(c["origins"])))
    if len(cases) % len(pairs):
        raise ValueError("balanced source allocation required")
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(8503)
    trials, keys = [], {}
    directory = output / "listening"
    # Allocate 3 distinct sources to each schedule/origin combination, then
    # shuffle presentation again. Assignment uses source indices, never scores.
    assignments = [
        (cases[int(i)], pairs[j % len(pairs)]) for j, i in enumerate(rng.permutation(len(cases)))
    ]
    registered(
        {
            "assignments": [[r["id"], seed, origin] for r, (seed, origin) in assignments],
            "seed": 8503,
            "conditions": [
                "untreated",
                "parent",
                "fresh",
                "repeat",
                "hidden_reference",
                "anchor_3500hz",
            ],
        },
        output / "allocation.json",
    )
    for i in rng.permutation(len(assignments)):
        case, (seed, origin) = assignments[int(i)]
        target, rate = read_sxa(Path(case["reference"]))
        dry, dry_rate = read_sxa(Path(case["input"]))
        if dry_rate != rate:
            raise ValueError("listening input rate differs")
        start, length = case["score_start"], case["score_length"]
        conditions = {"untreated": dry[start : start + length]}
        for name in (origin, seed + "/fresh/" + origin, seed + "/repeat/" + origin):
            wave, sr = read_sxa(run / "renders" / name / case["id"] / "native.sxa")
            if sr != rate:
                raise ValueError("listening render rate differs")
            conditions[name] = aligned_output(wave, start, length)
        trial, key = write_trial(
            directory / f"trial-{len(trials) + 1:02d}",
            target[start : start + length],
            conditions,
            rate,
            rng,
        )
        trials.append(trial)
        keys[trial["id"]] = {**key, "case": case["id"], "source": case["source"]}
    write_listener_files(directory, trials, c["sources"], "soundex-p85-blinded-v1")
    registered(keys, output / "private-key.json")
    receipt([p for p in output.rglob("*") if p.is_file()], output / "complete.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.run.resolve(), args.output.resolve())
