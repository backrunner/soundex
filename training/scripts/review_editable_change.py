"""P93 frozen native waveform, editable frame and recording-level comparisons."""

import itertools
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from evaluation.editable_support import feature_batches, trace_arrays
from evaluation.restoration_evidence import strict_paired_recordings
from models.editable_change import ARMS, change_risk, fusion_inputs
from models.fused_spectrum import BURN
from scripts.review_hf_level_change import render
from scripts.review_window_factorial import COHORTS, cases_with_controls, factor_effects
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_editable_change import REPLAY, paired_prediction
from scripts.run_fused_level_change import load_arm
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import batch_pool, clips_for

EDGES = (
    "editable_scalar-vs-whole_scalar",
    "editable_bins-vs-whole_bins",
    "whole_bins-vs-whole_scalar",
    "editable_bins-vs-editable_scalar",
)
FRAME_METRICS = (
    "direct_all_magnitude_rms",
    "fused_all_magnitude_rms",
    "direct_editable_magnitude_rms",
    "fused_editable_magnitude_rms",
)
PRIMARY = "editable_bins"


def frame_scores(root, case, report):
    trace = report["traces"]
    obs, w = trace_arrays(trace)
    group, slot, seed = case["group"], case["slot"], case["seed"]
    with np.load(root / "features" / seed / f"{group:03d}.npz") as data:
        truth = data["truth"][slot]
        np.testing.assert_array_equal(w, data["weights"][slot])
    with np.load(root / "observed" / (case["id"] + ".npz")) as data:
        np.testing.assert_array_equal(obs, data["observed"])
    sides = np.full(129, 2.0)
    sides[[0, -1]] = 1.0
    cal = np.sqrt(sides / (256 * np.sum(np.hanning(257)[:-1] ** 2)))

    def mag(db):
        return cal * 10 ** (np.clip(db.astype(float), -200, 100) / 20)

    target = mag(truth)
    direct = mag(
        np.asarray([h["prediction"] for h in trace], np.float32).reshape(-1, 2, 129)[BURN:-1, 0]
    )
    fused = mag(np.asarray([h["dsp"][0]["fused_db"] for h in trace], np.float32)[BURN:-1])
    high = np.arange(129) * case["rate"] >= 8000 * 256
    scores = {}
    for tag, a in (("direct", direct), ("fused", fused)):
        for region, s in (("all", high), ("editable", (w > 0) * high)):
            scores[f"{tag}_{region}_magnitude_rms"] = float(
                np.sqrt(np.mean(np.sum(((a - target) * s) ** 2, axis=1)))
            )
    for arm in ARMS:
        support = high * np.minimum(w[1:], w[:-1]) if arm.startswith("editable") else high
        if arm.endswith("bins"):
            error = (np.diff(fused, axis=0) - np.diff(target, axis=0)) * support
            energy = np.sum(error**2, axis=1)
        else:

            def delta(a, support=support):
                return np.linalg.norm(a[1:] * support, axis=1) - np.linalg.norm(
                    a[:-1] * support, axis=1
                )

            energy = (delta(fused) - delta(target)) ** 2
        scores[arm] = float(np.sqrt(np.mean(energy)))
    return scores


@torch.no_grad()
def correspondence(root, c, frames):
    actual = {(r["case"], r["path"]): r["scores"] for r in frames}
    out = []
    for seed, bank in c["schedules"].items():
        clips = clips_for(root, c, seed, "inputs")
        for offset in (0, len(bank) - 4):
            items = batch_pool(bank[offset : offset + 4], clips)
            fs = feature_batches(root, Path(c["prior"]), c, seed, offset, items)
            for origin, arm in itertools.product(c["origins"], ARMS):
                model = load_arm(root, c, seed, origin, arm)
                name = f"{seed}/{arm}/{origin}"
                for i, ((obj, ctx), (x, t, w)) in enumerate(zip(items, fs, strict=True), offset):
                    pred, rates = paired_prediction(model, obj.batch, ctx, x)
                    mag, truth = fusion_inputs(pred, x, t, w)
                    for rule in ARMS:
                        values = change_risk(mag, truth, w, rates, rule).tolist()
                        for j, v in enumerate(values):
                            case = f"{seed}-{i:03d}-{j}-paired"
                            ref = actual[case, name][rule]
                            out.append(
                                dict(
                                    case=case,
                                    path=name,
                                    rule=rule,
                                    proxy=v,
                                    native=ref,
                                    abs_error=abs(v - ref),
                                )
                            )
    registered(out, root / "correspondence.json")
    if len(out) != 2560 or not all(
        np.isfinite(r["abs_error"]) and r["abs_error"] <= 2e-5 for r in out
    ):
        raise ValueError("incomplete or out-of-bounds native objective correspondence")


def eligible(r, cases, seed, cohort, role):
    if not r["case"].endswith("-" + role):
        return False
    if cohort == "recheck":
        return True
    case = cases[r["case"]]
    return (
        case["seed"] == seed
        if cohort == "own"
        else case["seed"] != seed and case["other_unexposed"]
    )


def assess(root, c):
    cases, rows = cases_with_controls(root, c, additional=(Path(c["p92"]),))
    frames = [
        r
        for case in c["probes"]
        for r in read(root / "renders" / (case["id"] + "-paired") / "frame-scores.json")
    ]
    correspondence(root, c, frames)
    old = read(Path(c["evidence"]) / "support-endpoints.json")
    frame_records = [
        {**r, "scores": {k: r["scores"][k] for k in FRAME_METRICS}} for r in [*old, *frames]
    ]
    screen = []
    files = [
        root / "renders.json",
        root / "correspondence.json",
        root / "freeze-complete.json",
        root / "inputs.json",
    ]
    for seed, origin in itertools.product(c["schedules"], c["origins"]):

        def name(arm, seed=seed, origin=origin):
            if arm in ("untreated", "identity_dsp", "legacy"):
                return arm
            return origin if arm == "parent" else f"{seed}/{arm}/{origin}"

        for cohort, role in COHORTS:
            block = [r for r in rows if eligible(r, cases, seed, cohort, role)]
            sources = len({r["source"] for r in block})
            d = root / "assessment" / seed / origin / cohort / role
            for stage in ("native",) if role == "aac" else ("raw", "native"):
                use = [r for r in block if r["stage"] == stage]
                controls = [REPLAY, "shape", "fused", "control", "parent"]
                if stage == "native":
                    controls += ["untreated", "identity_dsp", "legacy"]
                contrasts = {*(a + "-vs-" + b for a in ARMS for b in controls), *EDGES}
                pairs = {}
                for edge in sorted(contrasts):
                    a, b = edge.split("-vs-")
                    pairs[edge] = strict_paired_recordings(use, name(a), name(b))
                dest = d / (stage + ".json")
                registered(pairs, dest)
                fx = d / (stage + "-factors.json")
                registered(
                    factor_effects(
                        pairs, edges=EDGES, names=("editable_minus_whole", "bins_minus_scalar")
                    ),
                    fx,
                )
                files.extend((dest, fx))
                if stage != "native" or role != "paired":
                    continue
                fr = [r for r in frame_records if eligible(r, cases, seed, cohort, role)]
                fp = {}
                for edge in sorted(
                    {*EDGES, *(a + "-vs-" + b for a in ARMS for b in ("fused", REPLAY, "shape"))}
                ):
                    a, b = edge.split("-vs-")
                    fp[edge] = strict_paired_recordings(fr, name(a), name(b))
                file = d / "frames.json"
                registered(fp, file)
                files.append(file)
                checks = {}

                def check(key, v, strict=True, checks=checks, sources=sources):
                    checks[key] = bool(
                        v["sources"] == sources
                        and not v["undefined_sources"]
                        and (v["mean_delta"] < 0 if strict else v["mean_delta"] <= 0)
                    )

                for comp in (REPLAY, "editable_scalar"):
                    for k in ("shape_change_power", "hf_attack_error_rms"):
                        check(k + "_vs_" + comp, pairs[PRIMARY + "-vs-" + comp][k])
                check(
                    "whole_magnitude_vs_p92",
                    pairs[PRIMARY + "-vs-" + REPLAY]["hf_magnitude_error_rms"],
                    strict=False,
                )
                check(
                    "editable_magnitude_vs_p91",
                    fp[PRIMARY + "-vs-fused"]["fused_editable_magnitude_rms"],
                )
                screen.append(
                    dict(seed=seed, origin=origin, cohort=cohort, sources=sources, checks=checks)
                )
    if len(screen) != 8:
        raise ValueError("missing prospective comparison")
    registered(
        dict(
            primary=PRIMARY,
            screen=screen,
            advance=all(all(r["checks"].values()) for r in screen),
            case_stage_rows=len(rows),
            native_frame_rows=len(frames),
        ),
        root / "decision.json",
    )
    receipt([*files, root / "decision.json"], root / "complete.json")


def review(root, c, workers):
    checked_receipt(root / "freeze-complete.json")
    prior = Path(c["p92"])
    checked_receipt(prior / "inputs.json")
    frozen = read(root / "frozen.json")
    verify(frozen["hashes"])
    models = {k: v for k, v in frozen["models"].items() if "/" in k and k.split("/")[1] in ARMS}
    if len(models) != 16:
        raise ValueError("incomplete frozen factorial")

    files = []
    for case in c["probes"]:
        dest = root / "inputs" / case["id"]
        dest.mkdir(exist_ok=True, parents=True)
        for role in ("paired", "clean"):
            f = dest / (role + ".sxa")
            shutil.copyfile(prior / "inputs" / case["id"] / f.name, f)
            files.append(f)
        with np.load(Path(c["evidence"]) / "support-inputs" / (case["id"] + ".npz")) as data:
            obs = root / "observed" / (case["id"] + ".npz")
            obs.parent.mkdir(exist_ok=True)
            np.savez_compressed(obs, observed=data["observed"])
            files.append(obs)
    expected = read(prior / "inputs.json")["files"]
    verify(
        {str(f): expected[str(prior / f.relative_to(root))] for f in files if f.suffix == ".sxa"}
    )
    receipt([prior / "inputs.json", *files], root / "inputs.json")
    tasks = [
        (root, c["binary"], models, r, role, c["p89"])
        for r in c["probes"]
        for role in ("paired", "clean")
    ]
    tasks.extend((root, c["binary"], models, r, "aac", c["p89"]) for r in c["aac"])
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(partial(render, frame_scorer=frame_scores), tasks), 1):
            if i % 32 == 0:
                print("completed native cases", i, flush=True)
    receipt(
        [
            root / "renders" / (r["id"] + "-" + role) / "complete.json"
            for _, _, _, r, role, _ in tasks
        ],
        root / "renders.json",
    )
    assess(root, c)
