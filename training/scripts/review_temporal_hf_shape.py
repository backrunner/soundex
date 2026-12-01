"""P89 native stereo assessment with recording-paired uncertainty."""

import argparse
import csv
import fcntl
import itertools
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from evaluation.band_attribution import phase_change_factors
from evaluation.longform_listening import write_listener_files, write_trial
from evaluation.native_shape_inputs import paired_features
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.rust_bridge import read_sxa
from models.fused_spectrum import BURN
from models.raw_hf_shape import hf_shape_risks
from scripts.audit_phase_routing import continued
from scripts.prepare_shape_listening import allocate
from scripts.review_endpoint_transport import native, wave_metrics
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_continuation_factorial import batch_pool
from scripts.run_longform_review import CODECS, checked_receipt, receipt
from scripts.run_raw_hf_shape import clips_for
from scripts.run_temporal_hf_shape import ARMS, components

START = BURN * 128
SHORT = (512 - BURN - 1) * 128


@torch.no_grad()
def fit_review(root, c):
    result = {}
    prior = Path(c["prior"])
    for seed, bank in c["schedules"].items():
        clips = clips_for(root, c, seed, "review")
        for group, idx in (("first", 0), ("last", len(bank) - 4)):
            batches = batch_pool(bank[idx : idx + 4], clips)
            features = paired_features(prior, c, seed, idx, batches)
            for origin, p in c["origins"].items():
                model, _ = continued(torch.load(p["path"], weights_only=False, map_location="cpu"))
                for arm in ("parent", "control", "shape", *ARMS):
                    if arm != "parent":
                        d = (root if arm in ARMS else prior) / "training" / seed / arm / origin
                        model.load_state_dict(
                            torch.load(d / "endpoint.pth", weights_only=False, map_location="cpu")[
                                "model"
                            ]
                        )
                    values = [
                        components(model, *item, x)
                        for item, x in zip(batches, features, strict=True)
                    ]
                    result[f"{seed}/{group}/{origin}/{arm}"] = {
                        name: mean(map(float, col))
                        for name, col in zip(
                            ("base", "static", "temporal"), zip(*values, strict=True), strict=True
                        )
                    }
    registered(result, root / "common-fit.json")


@torch.no_grad()
def scores(wave, target, rate):
    metrics, resolutions = wave_metrics(wave, target, rate)
    x, y = (torch.from_numpy(np.ascontiguousarray(v.T)).double() for v in (wave, target))
    static, temporal = hf_shape_risks(x, y, torch.full((2,), rate))
    metrics.update(static_risk=float(static.mean()), temporal_risk=float(temporal.mean()))
    return dict(scores=metrics, resolutions=resolutions)


def render(task):
    root, c, case = task
    torch.set_num_threads(1)
    d = root / "renders" / case["id"]
    if (d / "complete.json").exists():
        checked_receipt(d / "complete.json")
        return case["id"]
    dry, sr = read_sxa(Path(case["input"]))
    ref, rate = read_sxa(Path(case["ref"]))
    if not (sr == rate == case["rate"] and dry.shape == ref.shape):
        raise ValueError("unmatched stereo input")
    d.mkdir(parents=True, exist_ok=True)
    n = 10 * rate
    target = ref[START - 128 : START - 128 + n]
    short = bool(case["short_input"])
    dry_scores = {"long": scores(dry[START - 128 : START - 128 + n], target, rate)}
    if short:
        dry_scores["short/native"] = scores(
            dry[START - 128 : START - 128 + SHORT], target[:SHORT], rate
        )
    registered(dry_scores, d / "untreated.json")
    markers = [d / "untreated.json"]
    for label, graph in c["models"].items():
        cell = d / label
        marker = cell / "complete.json"
        markers.append(marker)
        if marker.exists():
            checked_receipt(marker)
            continue
        wave, meta = native(c["binary"], graph, case["input"], cell, None)
        if (
            wave.shape != ref.shape
            or meta["fusion_ablation"] != "current"
            or meta["condition_ablation"] != "native"
        ):
            raise ValueError("unexpected native policy or timeline")
        values = {"long": scores(wave[START : START + n], target, rate)}
        if short:
            with tempfile.TemporaryDirectory(dir=cell) as tmp:
                prefix, shadow = native(
                    c["binary"], graph, case["short_input"], Path(tmp), "stages"
                )
                if len(prefix) != 512 * 128 or not np.array_equal(prefix, wave[: len(prefix)]):
                    raise ValueError("native trace changes output PCM")
                raw = (
                    np.asarray(
                        [[ch["raw_ola"] for ch in hop["dsp"]] for hop in shadow["traces"]],
                        dtype=np.float32,
                    )
                    .transpose(0, 2, 1)
                    .reshape(-1, 2)
                )
                if raw.shape != prefix.shape or not np.isfinite(raw).all():
                    raise ValueError("invalid raw overlap-add trace")
                np.save(cell / "raw.npy", raw)
            for stage, pcm in (("raw", raw), ("native", prefix)):
                values["short/" + stage] = scores(pcm[START : START + SHORT], target[:SHORT], rate)
        registered(values, cell / "metrics.json")
        receipt(list(cell.iterdir()), marker)
    if case["role"] == "paired":
        factors = {}
        for seed, origin in itertools.product(c["schedules"], c["origins"]):

            def segment(arm, seed=seed, origin=origin):
                pcm, _ = read_sxa(d / seed / arm / origin / "output.sxa")
                return pcm[START : START + n]

            factors[f"{seed}/{origin}"] = phase_change_factors(
                segment("temporal"), segment("shape"), target, rate
            )
        registered(factors, d / "phase-factors.json")
        markers.append(d / "phase-factors.json")
    receipt(markers, d / "complete.json")
    return case["id"]


def contrasts(c, stage):
    for seed, origin in itertools.product(c["schedules"], c["origins"]):
        temporal, half, shape, joint = [
            f"{seed}/{arm}/{origin}" for arm in ("temporal", "half_static", "shape", "control")
        ]
        for b in (shape, half, joint, origin):
            yield temporal, b
        yield half, shape
        yield shape, joint
        if stage != "short/raw":
            for b in ("legacy", "untreated", "identity_dsp"):
                yield temporal, b


def assess(root, c, cases):
    dest = root / "assessment"
    dest.mkdir(exist_ok=True)
    rows = []
    for case in cases:
        d = root / "renders" / case["id"]
        checked_receipt(d / "complete.json")
        for label in ("untreated", *c["models"]):
            if label != "untreated":
                checked_receipt(d / label / "complete.json")
            for stage, values in read(
                d / ("untreated.json" if label == "untreated" else label + "/metrics.json")
            ).items():
                rows.append(
                    dict(
                        source=case["source"],
                        role=case["role"],
                        codec=case["codec"],
                        path=label,
                        stage=stage,
                        case=case["id"],
                        scores=values["scores"],
                    )
                )
    with (dest / "comparisons.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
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
            )
        )
        for stage in ("long", "short/raw", "short/native"):
            for cohort in (
                ("paired", *CODECS, "identity") if stage == "long" else (CODECS[0], "identity")
            ):
                records = [
                    r
                    for r in rows
                    if r["stage"] == stage
                    and (r["codec"] == cohort or (cohort == "paired" and r["role"] == "paired"))
                ]
                result = {}
                for a, b in contrasts(c, stage):
                    stats = strict_paired_recordings(records, a, b)
                    result[a + "-vs-" + b] = stats
                    for k, v in stats.items():
                        writer.writerow(
                            (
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
                            )
                        )
                registered(result, dest / stage / (cohort + ".json"))
    receipt(
        [
            root / "freeze-complete.json",
            root / "renders.json",
            root / "common-fit.json",
            *(p for p in dest.rglob("*") if p.is_file()),
        ],
        root / "complete.json",
    )


def listening(root, c, cases):
    out = root / "blinded"
    checked_receipt(out / "registered.json")
    plan = read(out / "allocation.json")
    cases = {case["id"]: case for case in cases}
    rng = np.random.default_rng(plan["presentation_seed"])
    directory = out / "listening"
    trials, keys = [], {}
    for i in rng.permutation(len(plan["assignments"])):
        row = plan["assignments"][int(i)]
        case = cases[row["case"]]
        ref, rate = read_sxa(Path(case["ref"]))
        dry, _ = read_sxa(Path(case["input"]))
        n = 10 * rate
        target = ref[START - 128 : START - 128 + n]
        conditions = {"untreated": dry[START - 128 : START - 128 + n]}
        seed, origin = row["seed"], row["origin"]
        for label in (origin, *(f"{seed}/{arm}/{origin}" for arm in ("control", "shape", *ARMS))):
            wave, _ = read_sxa(root / "renders" / case["id"] / label / "output.sxa")
            conditions[label] = wave[START : START + n]
        trial, key = write_trial(
            directory / f"trial-{len(trials) + 1:02d}", target, conditions, rate, rng
        )
        trials.append(trial)
        keys[trial["id"]] = {**key, **row, "source": case["source"]}
    write_listener_files(directory, trials, c["sources"], "soundex-p89-blinded-v1")
    registered(keys, out / "private-key.json")
    receipt(
        [
            root / "complete.json",
            *(p for p in out.rglob("*") if p.is_file() and p != out / "complete.json"),
        ],
        out / "complete.json",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("allocate", "review", "listen"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(1)
    root = args.output.resolve()
    with (root / (args.mode + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.mode == "allocate":
                return allocate(root, root / "blinded")
            for marker in ("prepared", "pairs", "freeze-complete"):
                checked_receipt(root / (marker + ".json"))
            checked_receipt(root / "blinded/registered.json")
            c = read(root / "registration.json")
            frozen = read(root / "frozen.json")
            verify(frozen["hashes"])
            c["models"] = frozen["models"]
            cases = read(root / "cases.json")
            expected = {
                (s["audio_sha256"], codec) for s in c["sources"] for codec in (*CODECS, "identity")
            }
            if (
                len(cases) != len(expected)
                or {(r["source"], r["codec"]) for r in cases} != expected
            ):
                raise ValueError("incomplete panel")
            if args.mode == "listen":
                checked_receipt(root / "complete.json")
                return listening(root, c, cases)
            fit_review(root, c)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for case_id in pool.map(render, ((root, c, case) for case in cases)):
                    print("rendered", case_id, flush=True)
            receipt(
                [root / "renders" / case["id"] / "complete.json" for case in cases],
                root / "renders.json",
            )
            assess(root, c, cases)
        except BaseException:
            registered({"traceback": traceback.format_exc()}, root / (args.mode + "-failure.json"))
            raise


if __name__ == "__main__":
    main()
