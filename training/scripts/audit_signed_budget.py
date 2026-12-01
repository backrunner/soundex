"""Post-P98 fit-only clean correction power constraint and matched radial control."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from models.shared_support_probe import DIM
from models.signed_correction import (
    CorrectionModel,
    applied_change,
    basis_amplitudes,
    correction_db,
)
from scripts.audit_crossover_attribution import METRICS
from scripts.review_editable_change import eligible
from scripts.review_shared_support_probe import decreases, render
from scripts.review_window_factorial import COHORTS
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import CLEAN_METRICS, POLICY
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_shared_support_probe import export
from scripts.run_signed_correction import inventory

ARMS = ("budget_fit", "radial")


def constrained(total, rhs, clean, budget):
    """Fixed pooled ridge; increase the clean quadratic multiplier to its KKT root."""
    if not np.isfinite(budget) or budget <= 0 or total[0, 0] <= 0:
        raise ValueError("positive measured clean budget and fit energy required")
    scale = np.sqrt(np.maximum(np.diag(total), total[0, 0] * 1e-12))
    denom = np.outer(scale, scale)
    penalty = np.eye(len(rhs)) * 1e-6
    penalty[0, 0] = 0
    a = total / denom + penalty
    b = rhs / scale

    def at(lam):
        co = np.linalg.solve(a + lam * (clean / denom), b) / scale
        return co, float(co @ clean @ co)

    co, power = at(0.0)
    if power <= budget:
        return co, 0.0
    lo, hi = 0.0, 1.0
    while at(hi)[1] > budget:
        hi *= 2
        if hi > 2**60:
            raise ValueError("clean constraint root not bracketed")
    for _ in range(64):
        mid = (lo + hi) * 0.5
        if at(mid)[1] <= budget:
            hi = mid
        else:
            lo = mid
    return at(hi)[0], hi


def fit(root, p98, p97, c, seed):
    pri = read(p98 / f"fit-{seed}.json")
    old = read(p97 / f"fit-{seed}.json")
    paths = read(p97 / f"fit-grid-{seed}.json")["files"]
    verify(paths)
    clean = {o: np.zeros((2 * DIM, 2 * DIM)) for o in pri}
    for p in sorted(paths):
        with np.load(p) as z:
            x = z["x"][1]
            scale = basis_amplitudes(x)[0]
            for o in pri:
                w = np.concatenate((x * z[o][1, :, None], x * scale[:, None]), axis=-1)
                clean[o] += w.T @ w
    rec = {}
    for o in pri:
        co, lam = constrained(
            np.asarray(pri[o]["moments"]),
            np.asarray(pri[o]["target"]),
            clean[o],
            old[o]["power"][1],
        )
        rec[o] = dict(
            multiplier=lam,
            registered_budget=old[o]["power"][1],
            quadratic=float(co @ clean[o] @ co),
            coefs={"budget_fit": co.astype(np.float32).tolist()},
        )
    # Match the realized, magnitude-floor-aware clean power after constrained fitting.
    for o in pri:
        desired = 0.0
        unscaled = []
        lower = []
        upper = []
        base = np.array(pri[o]["coefs"]["signed_additive"], np.float32)
        co = np.array(rec[o]["coefs"]["budget_fit"], np.float32)
        for p in sorted(paths):
            with np.load(p) as z:
                x = z["x"][1:]
                d = z[o][1:]
                actual = applied_change(x, d, co, bounded=False)
                desired += float(np.sum(actual**2))
                scale, obs, cal = basis_amplitudes(x)
                unscaled.append(((x @ base[:DIM]) * d + (x @ base[DIM:]) * scale).ravel())
                lower.append((1e-10 * cal - obs).ravel())
                upper.append((1e5 * cal - obs).ravel())
        v = np.concatenate(unscaled)
        low = np.concatenate(lower)
        high = np.concatenate(upper)

        def power(t, v=v, low=low, high=high):
            return np.sum(np.clip(t * v, low, high) ** 2)

        lo, hi = 0.0, 1.0
        if power(hi) < desired:
            raise ValueError("radial attenuation cannot match budget")
        for _ in range(48):
            mid = (lo + hi) / 2
            if power(mid) > desired:
                hi = mid
            else:
                lo = mid
        rec[o].update(radial_scale=mid, actual_fit_power=desired, radial_power=float(power(mid)))
        rec[o]["coefs"]["radial"] = (base * mid).tolist()
    registered(rec, root / f"fit-{seed}.json")
    for o, v in rec.items():
        for arm, coef in v["coefs"].items():
            export(
                root,
                {"p96": read(p98 / "registration.json")["p96"]},
                c,
                seed,
                o,
                arm,
                coef,
                wrapper_cls=partial(CorrectionModel, bounded=False),
                transform=partial(correction_db, bounded=False),
                study="p98-signed-clean-budget",
            )


def grid(root, p98, p97, c, s, tag):
    src = s if tag == "fit" else next(z for z in c["schedules"] if z != s)
    info = read(p97 / "registration.json")["slots"][src]
    co = read(root / f"fit-{s}.json")
    old = read(p98 / f"{tag}-cases-{s}.json")
    ms = ("paired_rms", "clean_rms", "paired_power", "clean_power", "joint_power")
    rows = [
        {**r, "scores": {k: r["scores"][k] for k in ms}}
        for r in old
        if r["path"].split("/")[1] in ("signed_additive", "spectral", "parent", "clipped_additive")
    ]
    for p in sorted((p97 / f"{tag}-grid" / s).glob("*.npz")):
        with np.load(p) as z:
            y = np.stack((z["target"], np.zeros_like(z["target"])))
            for o, v in co.items():
                for arm, coef in v["coefs"].items():
                    ch = applied_change(z["x"], z[o], np.array(coef, np.float32), bounded=False)
                    power = ((ch - y) ** 2).sum(1) / int(z["frames"])
                    vals = [*np.sqrt(power), *power, power.mean()]
                    rows.append(
                        dict(
                            case=p.stem,
                            source=info[p.stem]["source"],
                            path=f"{o}/{arm}",
                            scores=dict(zip(ms, map(float, vals), strict=True)),
                        )
                    )
    sums = {
        o: {
            a: strict_paired_recordings(rows, f"{o}/budget_fit", f"{o}/{a}")
            for a in ("radial", "spectral", "parent", "signed_additive", "clipped_additive")
        }
        for o in co
    }
    registered(rows, root / f"{tag}-cases-{s}.json")
    registered(sums, root / f"{tag}-direct-{s}.json")


def review(root, p98, p97, c, workers):
    p96 = Path(read(p98 / "registration.json")["p96"])
    models = {
        f"{s}/{a}/{o}": str(root / "graphs" / s / a / o / "diagnostic.onnx")
        for s, a, o in itertools.product(c["schedules"], ARMS, c["origins"])
    }
    cases = {}
    tasks = []
    for role, group in (("paired", c["probes"]), ("clean", c["probes"]), ("aac", c["aac"])):
        for case in group:
            cases[case["id"] + "-" + role] = case
            tasks.append((root, p96, Path(c["p94"]), c["binary"], models, case, role))
    with ProcessPoolExecutor(workers) as ex:
        markers = list(ex.map(render, tasks))
    rows = []
    for m in markers:
        rows += read(m.parent / "scores.json")
        for p, arm in ((p97, "spectral"), (p98, "signed_additive")):
            d = p / "native" / m.parent.name
            checked_receipt(d / "complete.json")
            rows.extend(r for r in read(d / "scores.json") if "/" + arm + "/" in r["path"])
    checks = []
    files = []
    for s, o in itertools.product(c["schedules"], c["origins"]):
        t = read(root / f"transfer-direct-{s}.json")[o]
        checks.append(
            dict(
                s=s,
                o=o,
                role="grid",
                tests={
                    f"{a}/{k}": decreases(t[a][k], k == "paired_rms")
                    for a, k in itertools.product(
                        ("spectral", "radial"), ("paired_rms", "clean_rms")
                    )
                },
            )
        )
        for cohort, role in COHORTS:
            subset = [r for r in rows if eligible(r, cases, s, cohort, role)]
            cell = {}
            for stage in (POLICY,) if role == "aac" else (POLICY, "raw"):
                ctl = {
                    a: f"{s}/{a}/{o}/{stage}"
                    for a in ("radial", "signed_additive", "spectral", "hf_control")
                }
                if stage == POLICY:
                    ctl.update(untreated="untreated", identity="identity/" + POLICY)
                cell[stage] = {
                    a: strict_paired_recordings(subset, f"{s}/budget_fit/{o}/{stage}", key)
                    for a, key in ctl.items()
                }
            f = root / "assessment" / s / o / cohort / (role + ".json")
            f.parent.mkdir(exist_ok=True, parents=True)
            registered(cell, f)
            files.append(f)
            if cohort == "cross":
                aa, mm = (
                    (("radial", "spectral"), METRICS)
                    if role == "paired"
                    else (("hf_control",), CLEAN_METRICS)
                )
                checks.append(
                    dict(
                        s=s,
                        o=o,
                        role=role,
                        tests={
                            f"{a}/{k}": decreases(
                                cell[POLICY][a][k], role == "paired" and k == mm[0]
                            )
                            for a, k in itertools.product(aa, mm)
                        },
                    )
                )
    assert len(markers) == 176 and len(checks) == 12
    registered(
        dict(checks=checks, passed=all(all(r["tests"].values()) for r in checks)),
        root / "decision.json",
    )
    receipt(markers, root / "native-cases.json")
    receipt(
        [
            *files,
            root / "native-cases.json",
            root / "frozen.json",
            root / "decision.json",
            *(
                root / f"{t}-{kind}-{s}.json"
                for t, kind, s in itertools.product(
                    ("fit", "transfer"), ("cases", "direct"), c["schedules"]
                )
            ),
        ],
        root / "complete.json",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "fit", "freeze", "direct", "review"))
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--seed", choices=("851", "852"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    p98 = a.primary.resolve()
    root = p98 / "budget"
    script = Path(__file__).resolve()
    preg = read(p98 / "registration.json")
    p97 = Path(preg["prior"])
    c = read(Path(preg["p96"]) / "registration.json")
    torch.set_num_threads(1)
    if a.mode == "prepare":
        root.mkdir(parents=True, exist_ok=False)
        dest = root / script.name
        dest.write_bytes(script.read_bytes())
        checked_receipt(p98 / "frozen.json")
        registered(
            dict(
                study="Post-primary direct inspection, prospective extension. Preserve P98 decision. No release gate changes.",
                hypothesis="Constrain nominal pre-floor clean correction power on the shared fit bins to the previously sealed P97 spectral fit power. Solve the convex quadratic KKT system keeping original standardized ridge fixed; compare to radial attenuation of the exact P98 unconstrained head matched to constrained realized clean fit power after amplitude flooring. Source data, exposure and comparison endpoints stay fixed. Registered grid and native criteria match primary with radial replacing the clipped twin. Freeze all eight graphs before extension transfer scoring; all evaluation panels are rechecks.",
                hashes={
                    str(q): sha256_file(q)
                    for q in (
                        dest,
                        p98 / "frozen.json",
                        p98 / "registration.json",
                        *(p98 / f"fit-{s}.json" for s in c["schedules"]),
                    )
                },
            ),
            root / "registration.json",
        )
        return
    verify(read(root / "registration.json")["hashes"])
    if script.parent != root or not inventory(c):
        raise ValueError("use frozen source and original reservations")
    if a.mode == "fit":
        return fit(root, p98, p97, c, a.seed)
    if a.mode == "freeze":
        markers = list((root / "graphs").rglob("complete.json"))
        if len(markers) != 8:
            raise ValueError("incomplete exports")
        for m in markers:
            checked_receipt(m)
        return receipt(
            [
                *markers,
                root / "registration.json",
                *(root / f"fit-{s}.json" for s in c["schedules"]),
            ],
            root / "frozen.json",
        )
    checked_receipt(root / "frozen.json")
    if a.mode == "direct":
        for t in ("fit", "transfer"):
            grid(root, p98, p97, c, a.seed, t)
    else:
        review(root, p98, p97, c, a.workers)


if __name__ == "__main__":
    main()
