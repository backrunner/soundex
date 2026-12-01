"""P98 signed range and independent HF-amplitude basis on P97's sealed crops."""

import argparse
import fcntl
import itertools
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from evaluation.longform_review import history_files
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from models.shared_support_probe import DIM, solve
from models.signed_correction import (
    CorrectionModel,
    applied_change,
    basis_amplitudes,
    correction_db,
)
from scripts.audit_crossover_attribution import METRICS
from scripts.audit_fused_spectrum import snapshot
from scripts.review_editable_change import eligible
from scripts.review_shared_support_probe import decreases, render
from scripts.review_window_factorial import COHORTS
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import CLEAN_METRICS, POLICY
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_shared_support_probe import export
from scripts.run_spectral_attribution import catalogs

ARMS = ("signed_gain", "clipped_additive", "signed_additive")
PRIMARY = ARMS[-1]


def inventory(c):
    repo = Path(c["repository"])
    return list(map(str, catalogs(repo))) == c["evaluation_catalogs"] and all(
        str(p) in c["hashes"]
        for p in set(history_files(repo / "data")) | set((repo / "data/catalogs").glob("*.jsonl"))
    )


def prepare(root, prior):
    root.mkdir(parents=True, exist_ok=False)
    old = read(prior / "registration.json")
    c = read(Path(old["p96"]) / "registration.json")
    checked_receipt(prior / "evidence-complete.json")
    verify(old["hashes"])
    if not inventory(c):
        raise ValueError("registered source reservations changed")
    snapshot(root)
    paths = [
        prior / "complete.json",
        prior / "evidence-complete.json",
        prior / "registration.json",
        prior / "frozen.json",
        prior / "native-cases.json",
        *(root / "source").rglob("*"),
    ]
    for seed in c["schedules"]:
        paths.append(prior / f"fit-{seed}.json")
        for tag in ("fit", "transfer"):
            marker = prior / f"{tag}-grid-{seed}.json"
            checked_receipt(marker)
            paths += [marker, prior / f"{tag}-grid-cases-{seed}.json"]
    registered(
        dict(
            prior=str(prior),
            p96=old["p96"],
            hashes={str(p): sha256_file(p) for p in paths if p.is_file()},
            hypothesis="On shared active HF positions, allow the same P97 frozen residual to change sign and exceed unity, and add an independent term scaled by current input HF RMS. Fit signed amplitudes against original lossless spectra including zero clean targets.",
            fit="Use all 640 original paired and identity slots per schedule. Exact same physical grid, two origins and two schedules, pooled FP64 normal equations, fixed 1e-6 standardized ridge on slopes; first intercept unpenalized. Gain-only unclips the exact P97 spectral coefficients. For the other two arms fit 16 coefficients once on columns [parent residual times eight inputs, current HF scale times same eight inputs]. Compare identical coefficients unrestricted or projected back to the observed-parent interval. Clamp final absolute amplitude to the native dB range. Phase, geometry, training crop exposure and DSP policy fixed.",
            gate="In every cross-schedule cell the signed additive arm must lower direct paired grid RMS without raising clean grid RMS vs both its identical-coefficient clipped control and P97 spectral. For actual Rust localized output require lower paired HF magnitude RMS, no higher shape-change power or attack RMS versus both controls; clean HF magnitude and full PCM RMS must not rise vs frozen P96 hf_control. Report incremental contrast vs unrestricted gain alone, P97 clean-power scalar, frozen and untreated/identity separately. All sources defined; gates use means; 2000 recording-paired bootstrap draws seed 71. No intermediate selection, new holdout or release.",
            coverage="Reuse both work-isolated P97 transfer panels, all 80 paired+80 clean native slots, and 16 exposed stereo AAC works. Keep raw mono OLA and combined output separate. Causal input only. No new generator updates.",
        ),
        root / "registration.json",
    )
    receipt([root / "registration.json"], root / "prepared.json")


def fit(root, prior, old, c, seed):
    paths = read(prior / f"fit-grid-{seed}.json")["files"]
    verify(paths)
    original = read(prior / f"fit-{seed}.json")
    moments = {o: np.zeros((2 * DIM, 2 * DIM)) for o in original}
    rhs = {o: np.zeros(2 * DIM) for o in original}
    for path in sorted(paths):
        with np.load(path) as z:
            x = z["x"]
            scale = basis_amplitudes(x)[0]
            for o in original:
                design = np.concatenate((x * z[o][..., None], x * scale[..., None]), axis=-1)
                matrix = design.reshape(-1, 2 * DIM)
                moments[o] += matrix.T @ matrix
                rhs[o] += design[0].T @ z["target"]
    result = {}
    for o in original:
        np.testing.assert_allclose(
            moments[o][:DIM, :DIM], original[o]["moments"], rtol=1e-12, atol=1e-22
        )
        np.testing.assert_allclose(rhs[o][:DIM], original[o]["target"], rtol=1e-12, atol=1e-22)
        gain = original[o]["coefs"]["spectral"] + [0.0] * DIM
        signed = solve(moments[o], rhs[o], 2 * DIM).tolist()
        result[o] = dict(
            coefs=dict(signed_gain=gain, clipped_additive=signed, signed_additive=signed),
            moments=moments[o].tolist(),
            target=rhs[o].tolist(),
        )
    registered(result, root / f"fit-{seed}.json")
    for o, v in result.items():
        for arm, coef in v["coefs"].items():
            bounded = arm == "clipped_additive"
            export(
                root,
                old,
                c,
                seed,
                o,
                arm,
                coef,
                wrapper_cls=partial(CorrectionModel, bounded=bounded),
                transform=partial(correction_db, bounded=bounded),
                study="p98-signed-correction",
            )


def freeze(root, c):
    files = [root / "prepared.json"]
    for s in c["schedules"]:
        files.append(root / f"fit-{s}.json")
        for o, arm in itertools.product(c["origins"], ARMS):
            marker = root / "graphs" / s / arm / o / "complete.json"
            checked_receipt(marker)
            files.append(marker)
    receipt(files, root / "frozen.json")


def direct(root, prior, old, c, seed, tag):
    src = seed if tag == "fit" else next(s for s in c["schedules"] if s != seed)
    paths = read(prior / f"{tag}-grid-{seed}.json")["files"]
    verify(paths)
    fitted = read(root / f"fit-{seed}.json")
    previous = read(prior / f"{tag}-grid-cases-{seed}.json")
    rows = [
        r
        for r in previous
        if r["path"].split("/")[-1] in ("spectral", "clean_power", "geometry", "parent", "observed")
    ]
    ranges = []
    for path in sorted(paths):
        key = Path(path).stem
        source = old["slots"][src][key]["source"]
        with np.load(path) as z:
            x = z["x"]
            y = np.stack((z["target"], np.zeros_like(z["target"])))
            frames = int(z["frames"])
            for o, fit_record in fitted.items():
                d = z[o]
                for arm in (*ARMS, "swapped"):
                    coef = np.array(
                        fit_record["coefs"][PRIMARY if arm == "swapped" else arm], np.float32
                    )
                    change = applied_change(
                        x, d, coef, bounded=arm == "clipped_additive", swap=arm == "swapped"
                    )
                    power = ((change - y) ** 2).sum(1) / frames
                    treatment = (change**2).sum(1) / frames
                    scores = dict(
                        paired_rms=float(np.sqrt(power[0])),
                        clean_rms=float(np.sqrt(power[1])),
                        joint_power=float(power.mean()),
                        paired_power=float(power[0]),
                        clean_power=float(power[1]),
                        paired_change_power=float(treatment[0]),
                        clean_change_power=float(treatment[1]),
                        reference_correction_power=float((y[0] ** 2).sum() / frames),
                    )
                    rows.append(dict(case=key, source=source, path=f"{o}/{arm}", scores=scores))
                    if arm == PRIMARY:
                        reverse = change * d < 0
                        beyond = (change * d > 0) & (abs(change) > abs(d))
                        ranges.append(
                            dict(
                                case=key,
                                source=source,
                                origin=o,
                                positions=d.shape[1],
                                total=treatment.tolist(),
                                reverse=((change**2 * reverse).sum(1) / frames).tolist(),
                                beyond=((change**2 * beyond).sum(1) / frames).tolist(),
                                zero_parent=((change**2 * (d == 0)).sum(1) / frames).tolist(),
                            )
                        )
    summaries = {}
    for o in c["origins"]:
        summaries[o] = {
            a: strict_paired_recordings(rows, f"{o}/{PRIMARY}", f"{o}/{a}")
            for a in (
                "signed_gain",
                "clipped_additive",
                "spectral",
                "clean_power",
                "geometry",
                "parent",
                "observed",
                "swapped",
            )
        }
    files = []
    for n, v in (("direct", summaries), ("cases", rows), ("ranges", ranges)):
        p = root / f"{tag}-{n}-{seed}.json"
        registered(v, p)
        files.append(p)
    receipt(files, root / f"{tag}-direct-{seed}-complete.json")


def review(root, prior, old, c, workers):
    models = {}
    for s, o, a in itertools.product(c["schedules"], c["origins"], ARMS):
        d = root / "graphs" / s / a / o
        checked_receipt(d / "complete.json")
        models[f"{s}/{a}/{o}"] = str(d / "diagnostic.onnx")
    tasks = []
    cases = {}
    for role, group in (("paired", c["probes"]), ("clean", c["probes"]), ("aac", c["aac"])):
        for case in group:
            cases[case["id"] + "-" + role] = case
            tasks.append((root, Path(old["p96"]), Path(c["p94"]), c["binary"], models, case, role))
    with ProcessPoolExecutor(workers) as pool:
        markers = []
        for i, m in enumerate(pool.map(render, tasks), 1):
            markers.append(m)
            if i % 32 == 0:
                print("completed native cases", i, flush=True)
    rows = []
    for m in markers:
        rows += read(m.parent / "scores.json")
        prior_d = prior / "native" / m.parent.name
        checked_receipt(prior_d / "complete.json")
        rows.extend(
            r
            for r in read(prior_d / "scores.json")
            if r["path"].split("/")[1:2] in (["spectral"], ["clean_power"])
        )
    checks = []
    files = []
    for s, o in itertools.product(c["schedules"], c["origins"]):
        grid = read(root / f"transfer-direct-{s}.json")[o]
        checks.append(
            dict(
                seed=s,
                origin=o,
                stage="grid",
                checks={
                    f"{a}/{k}": decreases(grid[a][k], k == "paired_rms")
                    for a, k in itertools.product(
                        ("clipped_additive", "spectral"), ("paired_rms", "clean_rms")
                    )
                },
            )
        )
        for cohort, role in COHORTS:
            selected = [r for r in rows if eligible(r, cases, s, cohort, role)]
            cell = {}
            for stage in (POLICY,) if role == "aac" else (POLICY, "raw"):
                label = f"{s}/{PRIMARY}/{o}/{stage}"
                controls = {
                    a: f"{s}/{a}/{o}/{stage}"
                    for a in (
                        "signed_gain",
                        "clipped_additive",
                        "spectral",
                        "clean_power",
                        "hf_control",
                        "hf_clean",
                    )
                }
                if stage == POLICY:
                    controls.update(identity="identity/" + POLICY, untreated="untreated")
                cell[stage] = {
                    a: strict_paired_recordings(selected, label, b) for a, b in controls.items()
                }
            p = root / "assessment" / s / o / cohort / (role + ".json")
            p.parent.mkdir(parents=True, exist_ok=True)
            registered(cell, p)
            files.append(p)
            if cohort == "cross":
                controls = ("clipped_additive", "spectral") if role == "paired" else ("hf_control",)
                ms = METRICS if role == "paired" else CLEAN_METRICS
                checks.append(
                    dict(
                        seed=s,
                        origin=o,
                        stage=role,
                        checks={
                            f"{a}/{k}": decreases(
                                cell[POLICY][a][k], role == "paired" and k == ms[0]
                            )
                            for a, k in itertools.product(controls, ms)
                        },
                    )
                )
    if len(markers) != 176 or len(checks) != 12:
        raise ValueError("incomplete panel")
    registered(
        dict(
            checks=checks,
            passed=all(all(v["checks"].values()) for v in checks),
            score_paths=len(rows),
        ),
        root / "decision.json",
    )
    receipt(markers, root / "native-cases.json")
    receipt(
        [
            *files,
            root / "native-cases.json",
            root / "decision.json",
            root / "frozen.json",
            *(
                root / f"{t}-direct-{s}-complete.json"
                for s, t in itertools.product(c["schedules"], ("fit", "transfer"))
            ),
        ],
        root / "complete.json",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "fit", "freeze", "direct", "review"))
    p.add_argument("--prior", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", choices=("851", "852"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    root = a.output.resolve()
    if a.mode == "prepare":
        return prepare(root, a.prior.resolve())
    if a.mode in ("fit", "direct") and not a.seed:
        p.error("schedule required")
    torch.set_num_threads(1)
    with (root / (a.mode + (a.seed or "") + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            checked_receipt(root / "prepared.json")
            reg = read(root / "registration.json")
            verify(reg["hashes"])
            prior = Path(reg["prior"])
            old = read(prior / "registration.json")
            c = read(Path(old["p96"]) / "registration.json")
            if Path(__file__).resolve().parents[1] != root / "source/training" or not inventory(c):
                raise ValueError("source or reservation drift")
            if a.mode == "fit":
                return fit(root, prior, old, c, a.seed)
            if a.mode == "freeze":
                return freeze(root, c)
            checked_receipt(root / "frozen.json")
            if a.mode == "direct":
                for t in ("fit", "transfer"):
                    direct(root, prior, old, c, a.seed, t)
            else:
                review(root, prior, old, c, a.workers)
        except BaseException:
            registered(
                dict(traceback=traceback.format_exc()),
                root / (a.mode + (a.seed or "") + "-failure.json"),
            )
            raise


if __name__ == "__main__":
    main()
