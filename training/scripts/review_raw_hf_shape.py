"""P88 locked native comparisons for the one-factor raw HF shape experiment."""

import argparse
import csv
import fcntl
import itertools
import shutil
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import torch

from evaluation.native_shape_inputs import paired_features
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.restoration_panel import SIZES
from evaluation.rust_bridge import read_sxa
from models.fused_spectrum import BURN
from scripts.audit_phase_routing import continued
from scripts.review_endpoint_transport import render_case, wave_metrics
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_continuation_factorial import batch_pool
from scripts.run_longform_review import CODECS, checked_receipt, receipt
from scripts.run_raw_hf_shape import WEIGHT, clips_for, parts


def split_power(resolutions):
    scores = {}
    for band in ("hf", "band8000", "band12000", "band16000"):
        per = [resolutions[str(size)] for size in SIZES]
        total = mean(d[band + "_magnitude_error_rms"] ** 2 for d in per)
        level = mean(d[band + "_envelope_error_rms"] ** 2 for d in per)
        if total - level < -1e-12 * total:
            raise ValueError("invalid magnitude error decomposition")
        scores.update(
            {
                band + "_total_error_power": total,
                band + "_level_error_power": level,
                band + "_distribution_error_power": total - level,
            }
        )
    return scores


@torch.no_grad()
def fit_review(root, c):
    scores = {}
    for seed, bank in c["schedules"].items():
        clips = clips_for(root, c, seed, "common-review")
        for group, draws in [("first", bank[:4]), ("last", bank[-4:])]:
            batches = batch_pool(draws, clips)
            features = paired_features(
                root, c, seed, 0 if group == "first" else len(bank) - 4, batches
            )
            for origin, parent in c["origins"].items():
                model, _ = continued(
                    torch.load(parent["path"], map_location="cpu", weights_only=False)
                )
                for arm in ("parent", "control", "shape"):
                    if arm != "parent":
                        state = torch.load(
                            root / "training" / seed / arm / origin / "endpoint.pth",
                            map_location="cpu",
                            weights_only=False,
                        )
                        model.load_state_dict(state["model"])
                    risks = [
                        parts(model, *item, x) for item, x in zip(batches, features, strict=True)
                    ]
                    common, shape = [
                        mean(float(v) for v in col) for col in zip(*risks, strict=True)
                    ]
                    scores[f"{seed}/{group}/{origin}/{arm}"] = {
                        "common": common,
                        "paired_shape": shape,
                        "augmented": common + 0.5 * WEIGHT * shape,
                    }
    registered(scores, root / "common-fit.json")


def contrasts(c, stage):
    for seed, origin in itertools.product(c["schedules"], c["origins"]):
        treatment = f"{seed}/shape/{origin}"
        control = f"{seed}/control/{origin}"
        yield treatment, control
        for endpoint in (treatment, control):
            yield endpoint, origin
            if stage in ("long", "short/native"):
                for comparator in ("untreated", "legacy", "identity_dsp"):
                    yield endpoint, comparator


def assess(root, c, cases):
    rows = []
    for case in cases:
        d = root / "renders" / case["id"]
        checked_receipt(d / "complete.json")
        records = read(d / "records.json")
        current = {}
        for model in c["models"]:
            checked_receipt(d / model / "complete.json")
            meta = read(d / model / "runtime.json")
            if meta["fusion_ablation"] != "current" or meta["condition_ablation"] != "native":
                raise ValueError("unexpected diagnostic fusion policy")
            current[model] = read(d / model / "resolutions.json")
        for row in records:
            stage, label = row["stage"], row["path"]
            if not stage.startswith("frame/"):
                if label == "untreated":
                    dry, rate = read_sxa(Path(case["input"]))
                    target, _ = read_sxa(Path(case["ref"]))
                    start = (BURN - 1) * 128
                    length = rate * 10 if stage == "long" else (512 - BURN - 1) * 128
                    _, res = wave_metrics(
                        dry[start : start + length], target[start : start + length], rate
                    )
                else:
                    res = current[label][stage]
                row["scores"].update(split_power(res))
            rows.append(row)
    stages = sorted({r["stage"] for r in rows})
    dest = root / "assessment"
    dest.mkdir(exist_ok=True)
    with (dest / "comparisons.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "stage",
                "cohort",
                "candidate",
                "control",
                "metric",
                "sources",
                "undefined",
                "control_mean",
                "candidate_mean",
                "delta",
                "lower95",
                "upper95",
            ]
        )
        for stage in stages:
            cohorts = (
                ("paired", *CODECS, "identity") if stage == "long" else (CODECS[0], "identity")
            )
            for cohort in cohorts:
                records = [
                    r
                    for r in rows
                    if r["stage"] == stage
                    and (r["codec"] == cohort or (cohort == "paired" and r["role"] == "paired"))
                ]
                result = {}
                for a, b in contrasts(c, stage):
                    result[a + "-vs-" + b] = stats = strict_paired_recordings(records, a, b)
                    for k, v in stats.items():
                        writer.writerow(
                            [
                                stage,
                                cohort,
                                a,
                                b,
                                k,
                                v["sources"],
                                len(v["undefined_sources"]),
                                v.get("control_mean"),
                                v.get("candidate_mean"),
                                v.get("mean_delta"),
                                *v.get("paired_source_bootstrap_95", (None, None)),
                            ]
                        )
                registered(result, dest / stage / (cohort + ".json"))
    receipt(
        [
            root / "freeze-complete.json",
            root / "renders.json",
            root / "common-fit.json",
            root / "review-registered.json",
            *(p for p in dest.rglob("*") if p.is_file()),
        ],
        root / "complete.json",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    torch.set_num_threads(1)
    root = args.output.resolve()
    with (root / "review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            checked_receipt(root / "freeze-complete.json")
            checked_receipt(root / "pairs.json")
            c = read(root / "registration.json")
            frozen = read(root / "frozen.json")
            verify(frozen["hashes"])
            c["models"] = frozen["models"]
            cases = read(root / "cases.json")
            expected = {
                (r["audio_sha256"], codec) for r in c["sources"] for codec in (*CODECS, "identity")
            }
            if (
                len(cases) != len(expected)
                or {(r["source"], r["codec"]) for r in cases} != expected
            ):
                raise ValueError("incomplete paired prospective cases")
            source = root / "review-executed.py"
            if source.exists() and sha256_file(source) != sha256_file(Path(__file__)):
                raise ValueError("reviewer changed after freeze")
            if not source.exists():
                shutil.copyfile(__file__, source)
            receipt(
                [source, root / "freeze-complete.json", root / "prepared.json"],
                root / "review-registered.json",
            )
            fit_review(root, c)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for case_id in pool.map(render_case, ((root, c, case) for case in cases)):
                    print("rendered", case_id, flush=True)
            receipt(
                [root / "renders" / r["id"] / "complete.json" for r in cases], root / "renders.json"
            )
            assess(root, c, cases)
        except BaseException:
            registered({"traceback": traceback.format_exc()}, root / "review-failure.json")
            raise


if __name__ == "__main__":
    main()
