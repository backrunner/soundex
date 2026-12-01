"""P100 one-sided correction decisions on the frozen matched SoundEx panels."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.reversal_export import export
from models.reversal_benefit import BASE, FULL, INSTANT, counterfactual, lower_partials, predictors
from models.shared_support_probe import coordinates, solve
from models.signed_correction import basis_amplitudes
from scripts.audit_crossover_attribution import METRICS
from scripts.audit_fused_spectrum import snapshot
from scripts.review_editable_change import eligible
from scripts.review_shared_support_probe import decreases, render
from scripts.review_window_factorial import COHORTS
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_history_direction import history_bank
from scripts.run_localized_fidelity import CLEAN_METRICS, POLICY
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_signed_correction import inventory

ARMS = ("current", "instant", "offset", "harmonic", "repeated")
CONTROLS = ("current", "instant", "offset", "repeated", "spectral")
WIDTH = {"current": BASE, "instant": INSTANT, "harmonic": FULL, "offset": FULL}


def prepare(root, p99):
    checked_receipt(p99 / "evidence-complete.json")
    p = read(p99 / "registration.json")
    p97, p96 = Path(p["p97"]), Path(p["p96"])
    verify(read(p97 / "registration.json")["hashes"])
    if not inventory(read(p96 / "registration.json")):
        raise ValueError("reservation inventory changed")
    root.mkdir(parents=True, exist_ok=False)
    snapshot(root)
    files = [
        p99 / "evidence-complete.json",
        p99 / "p97-one-sided-complete.json",
        p97 / "registration.json",
        p96 / "registration.json",
        p97 / "frozen.json",
    ]
    for s in ("851", "852"):
        files.append(p97 / f"fit-{s}.json")
        files.extend(p97 / f"{tag}-grid-{s}.json" for tag in ("fit", "transfer"))
    files.extend(f for f in (root / "source").rglob("*") if f.is_file())
    registered(
        dict(
            p99=str(p99),
            p97=str(p97),
            p96=str(p96),
            hashes={str(f): sha256_file(f) for f in files},
            question="Does current and one-hop lower partial evidence help choose between the exact P97 output and reversing only its correction within physical limits? Compare all four frozen schedules/origins on every registered panel.",
            method="Follow original (f) or clip its opposite (v). Target benefit is (f-y)^2-(v-y)^2. Use paired original and zero clean residuals, both with equal role exposure. S=abs(f-v)*(observed+abs(f)+current HF RMS). Regress benefit/S with weight S by one standardized slope-ridge solve (1e-6); zero opportunity has zero weight. Choose reverse only for strictly positive predicted benefit. All arms use the same two physical options. Run on each physical channel and current eligible HF bin only.",
            controls="Current local coordinates and physical proposal, instantaneous harmonic arm, full harmonic arm using levels and local peak contrast at frequency/4,/5,/6 and one-hop changes, equal-width shifted control at +2 FFT bins, exact full coefficients with repeated current. Fit on the same 640 slots per schedule. No generator updates; one-hop history advances during inactivity and reset gives repeated current on its first hop. Freeze all 20 graphs before transfer.",
            gate="In all four cells: direct paired RMS lower than current, instant, shifted, repeated and P97; per-bin clean absolute change <= P97, direct clean RMS <= P97. Actual Rust paired magnitude strictly lower and within-band change power and attack RMS no higher than each of those five controls. Both native clean HF and PCM RMS no higher than P97 and P96 hf_control. Report opportunity recovered and false-switch cost, each source, raw and localized paths, untreated, identity and prior P99. Gates use recording means; 2,000 paired recording bootstraps seed 71. Exposed development music, stereo AAC rechecks and original source reservations retained.",
        ),
        root / "registration.json",
    )


def bank_features(current, previous, condition):
    x = coordinates(current, condition)
    features = [x]
    for offset in (0, 2):
        bands = lower_partials(current, offset)
        features.extend([bands, bands - lower_partials(previous, offset)])
    return torch.cat(features, -1)


def grids(root, reg, c, seed, tag):
    src = seed if tag == "fit" else next(k for k in c["schedules"] if k != seed)
    p97 = Path(reg["p97"])
    parent = read(p97 / f"fit-{seed}.json")
    slots = read(p97 / "registration.json")["slots"][src]
    mark = p97 / f"{tag}-grid-{seed}.json"
    checked_receipt(mark)
    checked_receipt(root / f"history-{src}.json")
    for name in sorted(read(mark)["files"]):
        slot = Path(name).stem
        bank = torch.from_numpy(np.load(root / "history" / src / (slot + ".npy"))).double()
        with np.load(name) as z:
            x = z["x"]
            if tag == "transfer":
                with np.load(p97 / "fit-grid" / src / (slot + ".npz")) as same:
                    np.testing.assert_array_equal(x, same["x"])
            hf, obs, cal = basis_amplitudes(x)
            target = np.stack((z["target"], np.zeros_like(z["target"])))
            for o, row in parent.items():
                f = np.clip(x @ np.array(row["coefs"]["spectral"], np.float32), 0, 1) * z[o]
                v = np.clip(-f, np.minimum(0, 1e-10 * cal - obs), np.maximum(0, 1e5 * cal - obs))
                if np.any(abs(v) > abs(f)):
                    raise ValueError("physical reversal exceeds original clean intervention bound")
                args = [torch.as_tensor(a, dtype=torch.float64) for a in (x, obs, hf, f, v)]
                design, scale = predictors(*args, bank[..., :6], bank[..., 6:12])
                shifted, _ = predictors(*args, bank[..., 12:18], bank[..., 18:24])
                yield (
                    o,
                    slot,
                    slots[slot]["source"],
                    int(z["frames"]),
                    target,
                    f,
                    v,
                    design.numpy(),
                    shifted.numpy(),
                    scale.numpy(),
                )


def fit(root, reg, c, seed):
    moments = {o: {a: np.zeros((FULL, FULL)) for a in ("harmonic", "offset")} for o in c["origins"]}
    rhs = {o: {a: np.zeros(FULL) for a in ("harmonic", "offset")} for o in c["origins"]}
    for o, _, _, _, y, f, v, x, shifted, scale in grids(root, reg, c, seed, "fit"):
        gain = counterfactual(f, v, y)
        np.testing.assert_allclose(gain, (f - y) ** 2 - (v - y) ** 2, rtol=1e-8, atol=1e-18)
        for a, design in (("harmonic", x), ("offset", shifted)):
            z = design.reshape(-1, FULL)
            moments[o][a] += z.T @ (scale.reshape(-1, 1) * z)
            rhs[o][a] += z.T @ gain.ravel()
    fits = {}
    for o in moments:
        cs = {}
        for a, n in WIDTH.items():
            basis = "offset" if a == "offset" else "harmonic"
            co = solve(moments[o][basis], rhs[o][basis], n)
            cs[a] = np.pad(co, (0, FULL - n)).tolist()
        cs["repeated"] = cs["harmonic"]
        fits[o] = dict(
            coefs=cs,
            moments={a: v.tolist() for a, v in moments[o].items()},
            rhs={a: v.tolist() for a, v in rhs[o].items()},
        )
    registered(fits, root / f"fit-{seed}.json")
    for o, arm in itertools.product(fits, ARMS):
        export(root, Path(reg["p97"]), seed, o, arm, fits[o]["coefs"][arm])


def direct(root, reg, c, seed, tag):
    fits = read(root / f"fit-{seed}.json")
    rows = []
    for o, slot, source, n, y, f, v, x, shifted, scale in grids(root, reg, c, seed, tag):
        gain = counterfactual(f, v, y)
        opportunity = np.maximum(gain[0], 0)
        valid = f != v
        for a in (*ARMS, "spectral", "oracle"):
            if a == "oracle":
                chosen = np.stack((gain[0] > 0, np.zeros_like(gain[1], dtype=bool)))
            elif a == "spectral":
                chosen = np.zeros_like(valid)
            else:
                co = np.array(fits[o]["coefs"][a])
                if a == "repeated":
                    co[INSTANT:] = 0
                chosen = ((shifted if a == "offset" else x) @ co > 0) & (scale > 0)
            delta = np.where(chosen, v, f)
            power = np.sum((delta - y) ** 2, axis=1) / n
            benefit = chosen[0] * gain[0]
            gross = np.maximum(benefit, 0).sum() / n
            adverse = np.maximum(-benefit, 0).sum() / n
            np.testing.assert_allclose(
                (gross - adverse),
                np.sum((f[0] - y[0]) ** 2 - (delta[0] - y[0]) ** 2) / n,
                atol=1e-18,
                rtol=1e-8,
            )
            if np.any(abs(delta[1]) > abs(f[1])):
                raise ValueError("direct clean bound failed")
            vals = dict(
                paired_rms=float(np.sqrt(power[0])),
                clean_rms=float(np.sqrt(power[1])),
                paired_power=float(power[0]),
                clean_power=float(power[1]),
                opportunity=float(opportunity.sum() / n),
                gross=gross,
                false_cost=adverse,
                net=gross - adverse,
                paired_switch_bins=int(np.sum(chosen[0] & valid[0])),
                clean_switch_bins=int(np.sum(chosen[1] & valid[1])),
                movable_paired_bins=int(valid[0].sum()),
            )
            rows.append(dict(case=slot, source=source, path=f"{o}/{a}", scores=vals))
    summaries = {
        o: {
            a: strict_paired_recordings(rows, f"{o}/harmonic", f"{o}/{a}")
            for a in (*CONTROLS, "oracle")
        }
        for o in fits
    }
    for v in summaries.values():
        assert max(v["spectral"]["clean_rms"]["source_deltas"].values()) <= 0
    paths = [root / f"{tag}-cases-{seed}.json", root / f"{tag}-direct-{seed}.json"]
    registered(rows, paths[0])
    registered(summaries, paths[1])
    receipt(paths, root / f"{tag}-direct-{seed}-complete.json")


def native(root, reg, c, workers):
    p96, p97, p99 = (Path(reg[key]) for key in ("p96", "p97", "p99"))
    models = {
        f"{s}/{a}/{o}": str(root / "graphs" / s / a / o / "diagnostic.onnx")
        for s, a, o in itertools.product(c["schedules"], ARMS, c["origins"])
    }
    cases = {}
    tasks = []
    for role, group in (("paired", c["probes"]), ("clean", c["probes"]), ("aac", c["aac"])):
        for t in group:
            cases[t["id"] + "-" + role] = t
            tasks.append((root, p96, Path(c["p94"]), c["binary"], models, t, role))
    with ProcessPoolExecutor(workers) as pool:
        marks = list(pool.map(render, tasks))
    rows = []
    for m in marks:
        rows += read(m.parent / "scores.json")
        for folder, a in ((p97, "spectral"), (p99, "history")):
            d = folder / "native" / m.parent.name
            checked_receipt(d / "complete.json")
            rows.extend(r for r in read(d / "scores.json") if "/" + a + "/" in r["path"])
    files = []
    checks = []
    for s, o in itertools.product(c["schedules"], c["origins"]):
        t = read(root / f"transfer-direct-{s}.json")[o]
        direct_tests = {a: decreases(t[a]["paired_rms"]) for a in CONTROLS}
        direct_tests["clean_vs_spectral"] = decreases(t["spectral"]["clean_rms"], False)
        checks.append(dict(seed=s, origin=o, role="direct", tests=direct_tests))
        for cohort, role in COHORTS:
            subset = [r for r in rows if eligible(r, cases, s, cohort, role)]
            cell = {}
            for stage in (POLICY,) if role == "aac" else (POLICY, "raw"):
                controls = {
                    a: f"{s}/{a}/{o}/{stage}"
                    for a in (*CONTROLS, "history", "hf_control", "hf_clean")
                }
                if stage == POLICY:
                    controls.update(untreated="untreated", identity="identity/" + POLICY)
                cell[stage] = {
                    a: strict_paired_recordings(subset, f"{s}/harmonic/{o}/{stage}", b)
                    for a, b in controls.items()
                }
            path = root / "assessment" / s / o / cohort / (role + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            registered(cell, path)
            files.append(path)
            if cohort == "cross":
                aa, mm = (
                    (CONTROLS, METRICS)
                    if role == "paired"
                    else (("hf_control", "spectral"), CLEAN_METRICS)
                )
                tests = {
                    f"{a}/{k}": decreases(cell[POLICY][a][k], role == "paired" and k == mm[0])
                    for a, k in itertools.product(aa, mm)
                }
                checks.append(dict(seed=s, origin=o, role=role, tests=tests))
    if len(checks) != 12 or len(marks) != 176:
        raise ValueError("incomplete native panel")
    registered(
        dict(checks=checks, passed=all(all(r["tests"].values()) for r in checks)),
        root / "decision.json",
    )
    receipt(marks, root / "native-cases.json")
    files.extend(
        root / f"{tag}-direct-{s}-complete.json"
        for s, tag in itertools.product(c["schedules"], ("fit", "transfer"))
    )
    receipt(
        [*files, root / "decision.json", root / "frozen.json", root / "native-cases.json"],
        root / "complete.json",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "bank", "fit", "freeze", "direct", "native"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prior", type=Path)
    p.add_argument("--seed", choices=("851", "852"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    root = a.output.resolve()
    if a.mode == "prepare":
        return prepare(root, a.prior.resolve())
    reg = read(root / "registration.json")
    verify(reg["hashes"])
    c = read(Path(reg["p96"]) / "registration.json")
    if Path(__file__).resolve().parents[1] != root / "source/training" or not inventory(c):
        raise ValueError("registered code or reservations changed")
    torch.set_num_threads(1)
    if a.mode in ("bank", "fit", "direct") and not a.seed:
        p.error("schedule required")
    if a.mode == "bank":
        return history_bank(root, reg, c, a.seed, bank_features)
    if a.mode == "fit":
        return fit(root, reg, c, a.seed)
    if a.mode == "freeze":
        files = [root / "registration.json"]
        for s in c["schedules"]:
            checked_receipt(root / f"history-{s}.json")
            files.extend((root / f"fit-{s}.json", root / f"history-{s}.json"))
            for o, arm in itertools.product(c["origins"], ARMS):
                mark = root / "graphs" / s / arm / o / "complete.json"
                checked_receipt(mark)
                files.append(mark)
        return receipt(files, root / "frozen.json")
    checked_receipt(root / "frozen.json")
    if a.mode == "direct":
        for tag in ("fit", "transfer"):
            direct(root, reg, c, a.seed, tag)
    else:
        native(root, reg, c, a.workers)


if __name__ == "__main__":
    main()
