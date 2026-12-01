"""Verify P94 waveform placement and score frozen factorial endpoints."""

import itertools
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from evaluation.native_shape_inputs import paired_features
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.rust_bridge import read_sxa
from models.fused_spectrum import phase_objective
from models.hf_output_objective import hf_output_risks
from models.hf_window_objective import window_level_risk
from models.raw_hf_shape import hf_shape_risk
from models.restoration_head import predict_budget
from scripts.review_editable_change import eligible
from scripts.review_hf_level_change import START, render
from scripts.review_window_factorial import COHORTS, cases_with_controls, factor_effects
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_fused_level_change import REGION, load_arm, placed_waves
from scripts.run_hf_output import PRIMARY, REPLAY, TERMS
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import WEIGHT, batch_pool, clips_for

EDGES = (
    "output_magnitude-vs-long_absolute",
    "output_joint-vs-output_movement",
    "output_movement-vs-long_absolute",
    "output_joint-vs-output_magnitude",
)
METRICS = ("hf_magnitude_error_rms", "shape_change_power", "hf_attack_error_rms")


@torch.no_grad()
def correspondence(root, c, *, before):
    records, fit = [], []
    p92 = Path(c["p92"])
    for seed, bank in c["schedules"].items():
        clips = clips_for(root, c, seed, "train")
        for offset in (0, len(bank) - 4):
            batches = batch_pool(bank[offset : offset + 4], clips)
            features = paired_features(Path(c["prior"]), c, seed, offset, batches)
            for origin, arm in itertools.product(c["origins"], ("parent",) if before else TERMS):
                model = load_arm(root, c, seed, origin, arm)
                name = origin if before else f"{seed}/{arm}/{origin}"
                base = Path(c["p90"]) if before else (p92 if arm == REPLAY else root)
                for index, ((obj, ctx), x) in enumerate(
                    zip(batches, features, strict=True), offset
                ):
                    b = obj.batch
                    raw, final, ref, rates = placed_waves(model, b, ctx, x)
                    common = phase_objective(
                        predict_budget(model, b, ctx)[0], b, include_fused=True
                    )
                    static = hf_shape_risk(raw, ref, rates).mean()
                    env = window_level_risk(final, ref, rates, REPLAY).mean()
                    m, s = hf_output_risks(final, ref, rates)
                    shared = (
                        common
                        + 0.5 * WEIGHT * static
                        + c["calibration"][seed]["weights"][REPLAY] * env
                    )
                    fit.append(
                        dict(
                            name=name,
                            seed=seed,
                            batch=index,
                            common=float(common),
                            raw_static=float(static),
                            reference_level=float(env),
                            p92_objective=float(shared),
                            magnitude=float(m.mean()),
                            movement=float(s.mean()),
                        )
                    )
                    for j in range(len(ref)):
                        case = f"{seed}-{index:03d}-{j}-paired"
                        directory = base / "renders" / case
                        scores = {
                            r["stage"]: r["scores"]
                            for r in read(directory / "scores.json")
                            if r["path"] == name
                        }
                        with np.load(directory / name / "audio.npz") as audio:
                            for stage, prediction, stored in (
                                ("raw", raw, "raw"),
                                ("native", final, "normal"),
                            ):
                                actual = torch.from_numpy(audio[stored][REGION, 0])[None]
                                proxy = prediction[j : j + 1]
                                diff = (proxy - actual).double()
                                target, rate = ref[j : j + 1], rates[j : j + 1]
                                a = [float(t) for t in hf_output_risks(proxy, target, rate)]
                                b_risk = [float(t) for t in hf_output_risks(actual, target, rate)]
                                independent = [
                                    scores[stage][METRICS[0]],
                                    scores[stage][METRICS[1]] ** 0.5,
                                ]
                                records.append(
                                    dict(
                                        case=case,
                                        model=name,
                                        stage=stage,
                                        peak=float(diff.abs().max()),
                                        rms=float(diff.square().mean().sqrt()),
                                        proxy=a,
                                        rust_risk=b_risk,
                                        independent=independent,
                                    )
                                )
    prefix = "preflight" if before else "endpoint"
    rows, fits = root / f"{prefix}-correspondence.json", root / f"{prefix}-common-fit.json"
    registered(records, rows)
    registered(fit, fits)
    expected = len(c["probes"]) * len(c["origins"]) * 2 * (1 if before else len(TERMS))
    if len(records) != expected or not all(
        r["peak"] <= 2**-14
        and r["rms"] <= 2e-5
        and np.allclose(r["rust_risk"], r["independent"], rtol=1e-10, atol=1e-15)
        for r in records
    ):
        raise ValueError("PCM alignment or independent final-output risks differ")
    receipt([rows, fits], root / f"{prefix}-complete.json")


def treatment_rows(root, c):
    bases = {**dict.fromkeys(TERMS, root), REPLAY: Path(c["p92"]), "editable_bins": Path(c["p93"])}
    rows = []
    for role, cases in (("paired", c["probes"]), ("aac", c["aac"])):
        for case in cases:
            name = case["id"] + "-" + role
            if role == "aac":
                dry, rate = read_sxa(Path(case["input"]))
                clean, sr = read_sxa(Path(case["ref"]))
            else:
                source = root / "inputs" / case["id"]
                dry, rate = read_sxa(source / "paired.sxa")
                clean, sr = read_sxa(source / "clean.sxa")
            if rate != sr or rate != case["rate"] or dry.shape != clean.shape:
                raise ValueError("intervention inputs differ")
            count = 10 * rate if role == "aac" else len(dry) - START - 128
            aligned = slice(START - 128, START - 128 + count)
            segment = slice(START, START + count)
            mask = np.fft.rfftfreq(count, 1 / rate) >= 8000
            sides = np.full(count // 2 + 1, 2.0)
            sides[0] = 1
            if count % 2 == 0:
                sides[-1] = 1

            def spectrum(wave, mask=mask, count=count):
                return np.fft.rfft(wave.astype(np.float64), axis=0)[mask] / count

            def power(z, weights=sides[mask, None]):
                return float(np.mean(np.sum(np.abs(z) ** 2 * weights, axis=0)))

            untreated, original = spectrum(dry[aligned]), spectrum(clean[aligned])
            for seed, origin, (arm, base) in itertools.product(
                c["schedules"], c["origins"], bases.items()
            ):
                if role != "aac" and seed != case["seed"] and not case["other_unexposed"]:
                    continue
                path = f"{seed}/{arm}/{origin}"
                f = base / "renders" / name / path
                if role == "aac":
                    wave, sr = read_sxa(f / "output.sxa")
                    if sr != rate:
                        raise ValueError("intervention render rate differs")
                else:
                    with np.load(f / "audio.npz") as audio:
                        wave = audio["normal"]
                if wave.shape != clean.shape:
                    raise ValueError("intervention render timeline differs")
                z = spectrum(wave[segment])
                rows.append(
                    dict(
                        case=name,
                        source=case["source"],
                        path=path,
                        scores=dict(
                            intervention_hf_power=power(z - untreated),
                            highband_power=power(z),
                            absolute_hf_power_error=abs(power(z) - power(original)),
                            original_error_hf_power=power(z - original),
                        ),
                    )
                )
    return rows


def assess(root, c):
    cases, rows = cases_with_controls(root, c, additional=(Path(c["p93"]), Path(c["p92"])))
    treatment = treatment_rows(root, c)
    intervention = root / "treatment-cases.json"
    registered(treatment, intervention)
    files = [
        root / f"{tag}.json"
        for tag in ("freeze-complete", "inputs", "renders", "endpoint-complete")
    ]
    files.append(intervention)
    screen = []
    for seed, origin in itertools.product(c["schedules"], c["origins"]):

        def label(arm, seed=seed, origin=origin):
            if arm in ("identity_dsp", "untreated", "legacy"):
                return arm
            return origin if arm == "parent" else f"{seed}/{arm}/{origin}"

        for cohort, role in COHORTS:
            block = [r for r in rows if eligible(r, cases, seed, cohort, role)]
            count = len({r["source"] for r in block})
            directory = root / "assessment" / seed / origin / cohort / role
            for stage in ("native",) if role == "aac" else ("raw", "native"):
                use = [r for r in block if r["stage"] == stage]
                controls = [REPLAY, "control", "parent", "shape", "fused", "editable_bins"]
                if stage == "native":
                    controls += ["identity_dsp", "legacy", "untreated"]
                edges = set(EDGES) | {
                    a + "-vs-" + b for a in TERMS if a != REPLAY for b in controls
                }
                pairs = {}
                for edge in sorted(edges):
                    a, b = edge.split("-vs-")
                    pairs[edge] = strict_paired_recordings(use, label(a), label(b))
                pair_file = directory / (stage + ".json")
                factor_file = directory / (stage + "-factors.json")
                registered(pairs, pair_file)
                registered(
                    factor_effects(
                        pairs, edges=EDGES, names=("add_magnitude", "add_shape_movement")
                    ),
                    factor_file,
                )
                files.extend((pair_file, factor_file))
                if stage == "native" and role == "paired":
                    values = pairs[PRIMARY + "-vs-" + REPLAY]
                    checks = {}
                    for index, key in enumerate(METRICS):
                        r = values[key]
                        checks[key] = bool(
                            r["sources"] == count
                            and not r["undefined_sources"]
                            and (r["mean_delta"] <= 0 if index == 0 else r["mean_delta"] < 0)
                        )
                    screen.append(
                        dict(
                            seed=seed,
                            origin=origin,
                            cohort=cohort,
                            source_count=count,
                            checks=checks,
                        )
                    )
            if role in ("paired", "aac"):
                subset = [r for r in treatment if eligible(r, cases, seed, cohort, role)]
                power = {}
                for arm in (REPLAY, "output_magnitude", "output_movement", "editable_bins"):
                    power[arm] = strict_paired_recordings(subset, label(PRIMARY), label(arm))
                file = directory / "treatment.json"
                registered(power, file)
                files.append(file)
    if len(screen) != 8:
        raise ValueError("expected eight registered TRAIN cells")
    result = root / "decision.json"
    registered(
        dict(
            primary=PRIMARY,
            advance=all(all(r["checks"].values()) for r in screen),
            screen=screen,
            case_stage_rows=len(rows),
        ),
        result,
    )
    receipt([*files, result], root / "complete.json")


def review(root, c, workers):
    checked_receipt(root / "freeze-complete.json")
    frozen = read(root / "frozen.json")
    verify(frozen["hashes"])
    prior = Path(c["p93"])
    source = read(prior / "inputs.json")["files"]
    files = []
    for case in c["probes"]:
        for role in ("paired", "clean"):
            rel = Path("inputs") / case["id"] / (role + ".sxa")
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copyfile(prior / rel, dest)
            files.append(dest)
    verify({str(p): source[str(prior / p.relative_to(root))] for p in files})
    receipt([prior / "inputs.json", *files], root / "inputs.json")
    models = {
        k: v
        for k, v in frozen["models"].items()
        if "/" in k and k.split("/")[1] in TERMS and k.split("/")[1] != REPLAY
    }
    if len(models) != 12:
        raise ValueError("incomplete factorial endpoints")
    tasks = [
        (root, c["binary"], models, r, role, c["p89"])
        for role, cases in (("paired", c["probes"]), ("clean", c["probes"]), ("aac", c["aac"]))
        for r in cases
    ]
    with ProcessPoolExecutor(workers) as pool:
        cases = []
        for i, case in enumerate(pool.map(render, tasks), 1):
            cases.append(root / "renders" / case / "complete.json")
            if i % 32 == 0:
                print("completed native cases", i, flush=True)
    receipt(cases, root / "renders.json")
    correspondence(root, c, before=False)
    assess(root, c)
