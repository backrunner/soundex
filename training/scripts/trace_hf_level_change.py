"""Post-hoc native attribution of the observed raw-to-output loss in level improvement."""

import argparse
import itertools
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from evaluation.hf_level_change import change_components
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import extended_panel, strict_paired_recordings
from evaluation.rust_bridge import read_sxa
from models.fused_spectrum import BURN
from scripts.audit_phase_transport import STAGES, execute
from scripts.run_consistency_followup import read, registered
from scripts.run_longform_review import checked_receipt, receipt

START = BURN * 128


def run(task):
    root, row, models, binary = task
    d = root / "inputs" / row["id"]
    case = row["id"] + "-paired"
    ref, rate = read_sxa(d / "clean.sxa")
    target = ref[START - 128 : -256]
    records = []
    for label, p in models.items():
        seed = label.split("/")[0]
        if seed != row["seed"] and not row["other_unexposed"]:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            final, report = execute(binary, p, d / "paired.sxa", Path(tmp) / "rust", "stages")
            traces = report["traces"]
            with np.load(root / "renders" / case / label / "audio.npz") as prior:
                if not np.array_equal(final, prior["normal"][:, 0]):
                    raise ValueError("new final PCM differs from the primary replay")
                stored = prior["raw"]
            for stage in STAGES:
                pcm = (
                    final[:, None]
                    if stage == "native"
                    else np.asarray([h["dsp"][0][stage] for h in traces], np.float32).reshape(-1, 1)
                )
                if stage == "raw_ola" and not np.array_equal(pcm, stored):
                    raise ValueError("new raw OLA differs from the primary replay")
                wave = pcm[START:-128]
                if wave.shape != target.shape:
                    raise ValueError("original-reference alignment changed")
                metrics = extended_panel(wave, target, rate)["metrics"]
                parts, _ = change_components(wave, target, rate)
                vals = {
                    m: metrics[m]
                    for m in ("hf_dynamics_error_rms", "hf_shape", "hf_magnitude_error_rms")
                }
                vals.update(
                    {
                        m: parts[m]
                        for m in ("level_rise_rms", "level_fall_rms", "shape_change_power")
                    }
                )
                records.append(
                    dict(
                        case=case,
                        source=row["source"],
                        cohort="own" if seed == row["seed"] else "cross",
                        path=label,
                        stage=stage,
                        scores=vals,
                    )
                )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root, out = args.run.resolve(), args.output.resolve()
    checked_receipt(root / "complete.json")
    out.mkdir(parents=True, exist_ok=False)
    c = read(root / "registration.json")
    f = read(root / "frozen.json")
    checked_receipt(root / "freeze-complete.json")
    registered(
        dict(
            script=sha256_file(Path(__file__)),
            frozen=sha256_file(root / "frozen.json"),
            trigger="Post-hoc. All eight observed raw TRAIN means improved on calibrated HF level dynamics but the final normal PCM attenuated or reversed those gains. Replay all 80 paired TRAIN slots on both matched level and full-static models, for both parents on own and eligible cross-schedule sources. Check raw and final PCM against the primary stored native traces. Measure original-reference level change, positive/negative changes and shape at every existing Rust shadow stage; pair the arm differences between adjacent stages per recording. No treatment, parameter or prospective criteria changed.",
        ),
        out / "stage-plan.json",
    )
    models = {k: v for k, v in f["models"].items() if "/level/" in k or "/shape/" in k}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [
            r
            for block in pool.map(run, ((root, r, models, c["binary"]) for r in c["probes"]))
            for r in block
        ]
    registered(rows, out / "stage-cases.json")
    results = {}
    transitions = {}
    for seed, origin, co in itertools.product(c["schedules"], c["origins"], ("own", "cross")):
        label = f"{seed}/level/{origin}"
        ctrl = f"{seed}/shape/{origin}"
        cell = f"{seed}/{origin}/{co}"
        selected = [r for r in rows if r["path"] in (label, ctrl) and r["cohort"] == co]
        results[cell] = {}
        transitions[cell] = {}
        differences = []
        for stage in STAGES:
            matching = [r for r in selected if r["stage"] == stage]
            results[cell][stage] = strict_paired_recordings(matching, label, ctrl)
            bycase = {(r["case"], r["path"]): r for r in matching}
            for r in matching:
                if r["path"] == label:
                    b = bycase[r["case"], ctrl]
                    differences.append(
                        dict(
                            source=r["source"],
                            case=r["case"],
                            path=stage,
                            scores={
                                m: r["scores"][m] - b["scores"][m]
                                if r["scores"][m] is not None and b["scores"][m] is not None
                                else None
                                for m in r["scores"]
                            },
                        )
                    )
        for before, after in itertools.pairwise(STAGES):
            transitions[cell][after + "-minus-" + before] = strict_paired_recordings(
                differences, after, before
            )
    registered(results, out / "stage-comparisons.json")
    registered(transitions, out / "stage-transitions.json")
    receipt([root / "complete.json", *sorted(out.glob("stage-*.json"))], out / "complete.json")


if __name__ == "__main__":
    main()
