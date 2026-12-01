"""P86 schedule interactions and trace-off native repeatability."""

import argparse
import itertools
import shutil
import subprocess
from pathlib import Path

from evaluation.adapter_runtime import environment
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.spectral_update_attribution import TERMS
from scripts.run_consistency_followup import read, registered
from scripts.run_continuation_factorial import effects
from scripts.run_longform_review import checked_receipt, receipt


def interactions(root, output, c):
    records = [r for p in (root / "scores").rglob("records.json") for r in read(p)]
    for route, role in itertools.product(("direct", "raw", "native"), ("paired", "identity")):
        rows = [r for r in records if r["stage"] == route and r["role"] == role]
        for seed, origin in itertools.product(("851", "852"), c["origins"]):
            results = {}
            for term in TERMS:
                paired = []
                for arm in ("fresh", "repeat"):
                    prefix = f"{seed}/{arm}/{origin}/"
                    paired.extend(effects(rows, prefix + "full", prefix + "omit_" + term, arm))
                results[term] = strict_paired_recordings(paired, "fresh", "repeat")
            registered(results, output / "interaction" / route / role / seed / (origin + ".json"))


def replay(root, output, c):
    graphs = {
        **c["controls"],
        **{k: e["graph"] for k, e in read(root / "frozen.json")["endpoints"].items()},
    }
    digests = {}
    for label, graph in graphs.items():
        previous = root / "native" / label / "0/0"
        destination = output / "native" / label
        destination.mkdir(parents=True, exist_ok=False)
        wave = destination / "output.sxa"
        subprocess.run(
            [
                c["binary"],
                graph,
                str(previous / "input.sxa"),
                str(wave),
                str(destination / "runtime.json"),
                "1",
            ],
            env=environment(),
            check=True,
            capture_output=True,
        )
        if sha256_file(wave) != sha256_file(previous / "output.sxa"):
            raise ValueError(f"trace-off repeat differs for {label}")
        digests[label] = sha256_file(wave)
    registered(digests, output / "repeatability.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "review"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, output = args.input.resolve(), args.output.resolve()
    if args.mode == "prepare":
        checked_receipt(root / "freeze-complete.json")
        output.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(__file__, output / "review.py")
        registered(
            {
                "input": str(root),
                "contrast": "For all six included term effects full-minus-omission, on all registered cases and stages, subtract repeated from fresh within each schedule/origin before recording resampling. Do not add conditional effects or select a term by a score.",
                "repeatability": "For every native graph replay the first compressed transfer input (draw 0, role 0) without trace, verify exact original traced PCM bytes. This is one-case numerical reproducibility only.",
            },
            output / "registration.json",
        )
        receipt(
            [
                output / "review.py",
                output / "registration.json",
                root / "registration.json",
                root / "frozen.json",
            ],
            output / "prepared.json",
        )
        return
    checked_receipt(output / "prepared.json")
    if read(output / "registration.json")["input"] != str(root) or sha256_file(
        Path(__file__)
    ) != sha256_file(output / "review.py"):
        raise ValueError("unregistered review inputs")
    checked_receipt(root / "complete.json")
    c = read(root / "registration.json")
    with (output / "review.started").open("x"):
        interactions(root, output, c)
        replay(root, output, c)
    receipt(
        [root / "complete.json", *(p for p in output.rglob("*") if p.is_file())],
        output / "complete.json",
    )


if __name__ == "__main__":
    main()
