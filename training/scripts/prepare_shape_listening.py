"""Balance P88 listening across every schedule, parent, codec and clean role."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from evaluation.longform_listening import write_listener_files, write_trial
from evaluation.rust_bridge import read_sxa
from models.fused_spectrum import BURN
from scripts.run_consistency_followup import read, registered
from scripts.run_longform_review import CODECS, checked_receipt, receipt


def allocate(run, out):
    checked_receipt(run / "prepared.json")
    checked_receipt(run / "pairs.json")
    plan = read(run / "registration.json")
    cases = {(v["index"], v["codec"]): v for v in read(run / "cases.json")}
    cells = list(
        itertools.product(sorted(plan["schedules"]), sorted(plan["origins"]), (*CODECS, "identity"))
    )
    sources = plan["sources"]
    if len(cells) != len(sources) or len(cases) != 4 * len(sources):
        raise ValueError("complete source and condition allocation required")
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(8803)
    assignment = [
        dict(case=cases[int(idx), codec]["id"], seed=seed, origin=origin)
        for idx, (seed, origin, codec) in zip(rng.permutation(len(sources)), cells, strict=True)
    ]
    registered(
        {"seed": 8803, "presentation_seed": 8804, "assignments": assignment, "input": str(run)},
        out / "allocation.json",
    )
    receipt(
        [
            run / "prepared.json",
            run / "pairs.json",
            out / "allocation.json",
            Path(__file__).resolve(),
        ],
        out / "registered.json",
    )


def pack(run, out):
    checked_receipt(run / "complete.json")
    checked_receipt(out / "registered.json")
    plan = read(out / "allocation.json")
    if plan["input"] != str(run):
        raise ValueError("different experiment directory")
    cases = {c["id"]: c for c in read(run / "cases.json")}
    rng = np.random.default_rng(plan["presentation_seed"])
    directory = out / "listening"
    trials, keys = [], {}
    for n in rng.permutation(len(plan["assignments"])):
        r = plan["assignments"][int(n)]
        c = cases[r["case"]]
        target, rate = read_sxa(Path(c["ref"]))
        dry, sr = read_sxa(Path(c["input"]))
        start = (BURN - 1) * 128
        length = rate * 10
        if sr != rate or rate != c["rate"]:
            raise ValueError("unaligned listening input")
        conditions = {"untreated": dry[start : start + length]}
        seed, origin = r["seed"], r["origin"]
        for label in (origin, f"{seed}/control/{origin}", f"{seed}/shape/{origin}"):
            wave, sr = read_sxa(run / "renders" / c["id"] / label / "output.sxa")
            if sr != rate:
                raise ValueError("unaligned native render")
            conditions[label] = wave[start + 128 : start + 128 + length]
        trial, key = write_trial(
            directory / f"trial-{len(trials) + 1:02d}",
            target[start : start + length],
            conditions,
            rate,
            rng,
        )
        trials.append(trial)
        keys[trial["id"]] = {**key, **r, "source": c["source"]}
    write_listener_files(
        directory, trials, read(run / "registration.json")["sources"], "soundex-p88-blinded-v1"
    )
    registered(keys, out / "private-key.json")
    receipt(
        [run / "complete.json", *(p for p in out.rglob("*") if p.is_file())], out / "complete.json"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("allocate", "pack"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (allocate if args.mode == "allocate" else pack)(args.run.resolve(), args.output.resolve())
