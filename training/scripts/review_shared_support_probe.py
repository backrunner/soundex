"""Direct shared-bin and actual Rust outcome review of the frozen P97 probes."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from evaluation.band_attribution import spectral_error_components
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.rust_bridge import read_sxa
from scripts.audit_crossover_attribution import METRICS, replay
from scripts.review_editable_change import eligible
from scripts.review_hf_level_change import START, scores
from scripts.review_window_factorial import COHORTS
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import CLEAN_METRICS, POLICY
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_shared_support_probe import ARMS


def direct(root, reg, c, seed, fit):
    src = seed if fit else next(s for s in c["schedules"] if s != seed)
    tag = "fit" if fit else "transfer"
    checked_receipt(root / f"{tag}-grid-{seed}.json")
    values = read(root / f"fit-{seed}.json")
    rows = []
    for path in sorted((root / f"{tag}-grid" / seed).glob("*.npz")):
        case = reg["slots"][src][path.stem]
        with np.load(path) as a:
            x = a["x"]
            target = np.stack([a["target"], np.zeros_like(a["target"])])
            frames = int(a["frames"])
            for o, v in values.items():
                d = a[o]
                gates = {
                    arm: np.clip(x @ np.array(coef, np.float32), 0, 1)
                    for arm, coef in v["coefs"].items()
                }
                gates.update(
                    parent=np.ones_like(d),
                    observed=np.zeros_like(d),
                    swapped=gates["spectral"][::-1],
                    oracle=np.clip(np.divide(target, d, out=np.zeros_like(d), where=d != 0), 0, 1),
                )
                for arm, g in gates.items():
                    change = g * d
                    powers = ((change - target) ** 2).sum(1) / frames
                    changed = (change**2).sum(1) / frames
                    q = dict(
                        paired_rms=float(np.sqrt(powers[0])),
                        clean_rms=float(np.sqrt(powers[1])),
                        joint_power=float(powers.mean()),
                        paired_power=float(powers[0]),
                        clean_power=float(powers[1]),
                        paired_change_power=float(changed[0]),
                        clean_change_power=float(changed[1]),
                        reference_correction_power=float((target[0] ** 2).sum() / frames),
                    )
                    rows.append(
                        dict(
                            case=path.stem,
                            source=case["source"],
                            path=f"{o}/{arm}",
                            scores=q,
                            bins=d.shape[1],
                        )
                    )
    rows_file = root / f"{tag}-grid-cases-{seed}.json"
    registered(rows, rows_file)
    summary = {}
    for o in values:
        summary[o] = {
            arm: strict_paired_recordings(rows, f"{o}/spectral", f"{o}/{arm}")
            for arm in (
                "scalar",
                "geometry",
                "clean_power",
                "parent",
                "observed",
                "oracle",
                "swapped",
            )
        }
        # Quantify the available improvement in this fixed residual family.
        summary[o]["oracle-vs-observed"] = strict_paired_recordings(
            rows, f"{o}/oracle", f"{o}/observed"
        )
    path = root / f"{tag}-direct-{seed}.json"
    registered(summary, path)
    receipt([path, rows_file], root / f"{tag}-direct-{seed}-complete.json")
    return summary


def render(task):
    root, p96, p94, binary, models, case, role = task
    torch.set_num_threads(1)
    case_id = case["id"] + "-" + role
    d = root / "native" / case_id
    d.mkdir(parents=True, exist_ok=True)
    if (d / "complete.json").exists():
        checked_receipt(d / "complete.json")
        return d / "complete.json"
    old = p96 / "review" / case_id
    checked_receipt(old / "complete.json")
    paths = {"untreated", "identity/" + POLICY}
    rows = [
        r
        for r in read(old / "case.json")
        if r["path"] in paths
        or (
            any("/" + a + "/" in r["path"] for a in ("hf_control", "hf_clean"))
            and r["path"].endswith(("/raw", "/" + POLICY))
        )
    ]
    aac = role == "aac"
    src = Path(case["input"]) if aac else p94 / "inputs" / case["id"] / (role + ".sxa")
    ref = Path(case["ref"]) if aac else src.with_name("clean.sxa")
    inp, rate = read_sxa(src)
    clean, sr = read_sxa(ref)
    if sr != rate or rate != case["rate"] or inp.shape != clean.shape:
        raise ValueError("unaligned source or channels")
    n = rate * 10 if aac else len(inp) - START - 128
    target = clean[START - 128 : START - 128 + n]
    dry = inp[START - 128 : START - 128 + n]
    for key, graph in models.items():
        if not aac and key.split("/")[0] != case["seed"] and not case["other_unexposed"]:
            continue
        native, _ = replay(binary, graph, src, POLICY, None)
        waves = {POLICY: native}
        if not aac:
            _, report = replay(binary, graph, src, "current", "stages")
            waves["raw"] = np.asarray(
                [h["dsp"][0]["raw_ola"] for h in report["traces"]], dtype=np.float32
            ).reshape(-1, 1)
            if case["group"] == 0 and case["slot"] == 0:
                repeated, localized = replay(binary, graph, src, POLICY, "trace")
                np.testing.assert_array_equal(native, repeated)
                for left, right in zip(report["traces"], localized["traces"], strict=True):
                    for name in ("features", "condition", "prediction"):
                        np.testing.assert_array_equal(left[name], right[name])
        for stage, wave in waves.items():
            if wave.shape != inp.shape:
                raise ValueError("changed physical timeline")
            w = wave[START : START + n]
            vals = scores(w, target, rate)[0]
            vals["intervention_hf_power"] = spectral_error_components(w, dry, rate)[
                "hf8k_error_power"
            ]
            rows.append(
                dict(case=case_id, source=case["source"], path=key + "/" + stage, scores=vals)
            )
    p = d / "scores.json"
    registered(rows, p)
    receipt([p], d / "complete.json")
    return d / "complete.json"


def decreases(row, strict=True):
    return bool(
        row["sources"] > 0
        and not row["undefined_sources"]
        and (row["mean_delta"] < 0 if strict else row["mean_delta"] <= 0)
    )


def assess(root, c, markers, cases):
    rows = [r for f in markers for r in read(f.parent / "scores.json")]
    direct_checks = []
    for seed in c["schedules"]:
        for o, v in read(root / f"transfer-direct-{seed}.json").items():
            direct_checks.append(
                dict(
                    seed=seed,
                    origin=o,
                    checks={
                        "paired_geometry": decreases(v["geometry"]["paired_rms"]),
                        "paired_clean_power": decreases(v["clean_power"]["paired_rms"]),
                        "clean_clean_power": decreases(v["clean_power"]["clean_rms"], False),
                        "swap_joint": decreases(v["swapped"]["joint_power"]),
                    },
                )
            )
    native = []
    files = []
    for seed, o, (cohort, role) in itertools.product(c["schedules"], c["origins"], COHORTS):
        group = [r for r in rows if eligible(r, cases, seed, cohort, role)]
        cell = {}
        for stage in (POLICY,) if role == "aac" else (POLICY, "raw"):
            prefix = f"{seed}/spectral/{o}/{stage}"
            pairs = {
                a: f"{seed}/{a}/{o}/{stage}"
                for a in ("scalar", "geometry", "clean_power", "hf_control", "hf_clean")
            }
            if stage == POLICY:
                pairs.update(untreated="untreated", identity="identity/" + POLICY)
            cell[stage] = {a: strict_paired_recordings(group, prefix, b) for a, b in pairs.items()}
        f = root / "assessment" / seed / o / cohort / (role + ".json")
        f.parent.mkdir(parents=True, exist_ok=True)
        registered(cell, f)
        files.append(f)
        if cohort == "cross":
            base = "clean_power" if role == "paired" else "hf_control"
            metrics = METRICS if role == "paired" else CLEAN_METRICS
            native.append(
                dict(
                    seed=seed,
                    origin=o,
                    role=role,
                    control=base,
                    checks={
                        k: decreases(cell[POLICY][base][k], role == "paired" and i > 0)
                        for i, k in enumerate(metrics)
                    },
                )
            )
    if len(native) != 8 or len(direct_checks) != 4 or len(markers) != 176:
        raise ValueError("incomplete panel")
    registered(
        dict(
            direct=direct_checks,
            native=native,
            score_paths=len(rows),
            passed=all(all(r["checks"].values()) for r in direct_checks + native),
        ),
        root / "decision.json",
    )
    receipt(markers, root / "native-cases.json")
    receipts = [
        root / f"{tag}-direct-{seed}-complete.json"
        for tag, seed in itertools.product(("fit", "transfer"), c["schedules"])
    ]
    receipt(
        [
            *files,
            *receipts,
            root / "native-cases.json",
            root / "decision.json",
            root / "frozen.json",
            root / "review-source-v2.json",
        ],
        root / "complete.json",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("register", "direct", "native"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", choices=("851", "852"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    root = a.output.resolve()
    script = Path(__file__).resolve()
    reg = read(root / "registration.json")
    c = read(Path(reg["p96"]) / "registration.json")
    if a.mode == "register":
        dest = root / "review-source-v2" / script.name
        dest.parent.mkdir(exist_ok=True)
        if not dest.is_file():
            dest.write_bytes(script.read_bytes())
        if sha256_file(dest) != sha256_file(script):
            raise ValueError("registered reviewer changed")
        return receipt([dest, root / "registration.json"], root / "review-source-v2.json")
    checked_receipt(root / "review-source-v2.json")
    if script.parent != root / "review-source-v2":
        raise ValueError("use frozen review script")
    checked_receipt(root / "frozen.json")
    if a.mode == "direct":
        if not a.seed:
            p.error("schedule required")
        for fit in (True, False):
            direct(root, reg, c, a.seed, fit)
        return
    models = {}
    for seed, o, arm in itertools.product(c["schedules"], c["origins"], ARMS):
        d = root / "graphs" / seed / arm / o
        checked_receipt(d / "complete.json")
        models[f"{seed}/{arm}/{o}"] = str(d / "diagnostic.onnx")
    tasks = []
    cases = {}
    for role, group in (("paired", c["probes"]), ("clean", c["probes"]), ("aac", c["aac"])):
        for case in group:
            cases[case["id"] + "-" + role] = case
            tasks.append((root, Path(reg["p96"]), Path(c["p94"]), c["binary"], models, case, role))
    with ProcessPoolExecutor(a.workers) as pool:
        markers = []
        for i, m in enumerate(pool.map(render, tasks), 1):
            markers.append(m)
            if i % 32 == 0:
                print("completed native cases", i, flush=True)
    assess(root, c, markers, cases)


if __name__ == "__main__":
    main()
