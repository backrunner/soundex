"""Fit P103 marginal predictors, calibrate on separate works, and score frozen native graphs."""

import argparse
import shutil
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
import torch

from evaluation.rendered_patch import CLEAN, PRIMARY, direct_rms, native_arrays
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.rust_bridge import read_sxa, write_sxa
from models.rendered_veto import RenderedVeto, fit_ridge
from scripts.audit_crossover_attribution import replay
from scripts.audit_rendered_patch import raw_wave
from scripts.prepare_rendered_veto import HOPS, REFERENCE, WINDOW, read_pair
from scripts.review_bin_actions import arrays_for_head
from scripts.review_hf_level_change import scores
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import POLICY
from scripts.run_longform_review import checked_receipt, receipt
from scripts.train_bin_actions import export_graph, freeze_script, net_from_checkpoint

ARMS = ("direct", "rendered")
OPTIONS = ("zero", "upper", "off")


def training_bank(root, s, o, tasks):
    chunks = []
    counts = defaultdict(list)
    for t in tasks:
        d = root / "labels" / s / o / t["slot"]
        checked_receipt(d / "complete.json")
        with np.load(d / "labels.npz") as z:
            for role in ("paired", "clean"):
                data = z[role + "_values"]
                n = len(data)
                total = int(z[role + "_candidates"])
                assert abs(data[:, 3].sum() - total) < 1e-7
                counts[role].append(dict(slot=t["slot"], candidates=total, drawn=n))
                if n:
                    chunks.append((t, role, z[role + "_x"], data))
    slots = Counter((t["corpus"], role, t["work"]) for t, role, _, _ in chunks)
    works = Counter((corpus, role) for corpus, role, _ in slots)
    xs = []
    targets = []
    weights = []
    roles = []
    for t, role, x, data in chunks:
        family = (t["corpus"], role)
        mass = (0.8 if family[0] == "music_library" else 0.2) * 0.5
        w = mass / (works[family] * slots[(*family, t["work"])])
        xs.append(x)
        weights.append(w * data[:, 3] / data[:, 3].sum())
        targets.append(data[:, :2] + (data[:, 2:3] if role == "clean" else 0))
        roles.extend([role] * len(x))
    wt = np.concatenate(weights)
    np.testing.assert_allclose(wt.sum(), 1, atol=1e-10)
    return np.concatenate(xs), np.concatenate(targets), wt, np.array(roles), dict(counts)


def graph(root, s, o, arm, option):
    return root / "graphs" / s / o / arm / option / "diagnostic.onnx"


def write_graph(src, dest, head, arm, option):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        export_graph(Path(src), d, head)
        model = onnx.load(d / "diagnostic.onnx")
        onnx.helper.set_model_props(
            model,
            {
                **{p.key: p.value for p in model.metadata_props},
                "soundex.study": f"p103-{arm}-{option}",
            },
        )
        onnx.checker.check_model(model, full_check=True)
        dest.mkdir(exist_ok=True, parents=True)
        onnx.save(model, dest / "diagnostic.onnx")
        shutil.copyfile(d / "export.json", dest / "export.json")
        receipt([dest / "diagnostic.onnx", dest / "export.json"], dest / "complete.json")


def fit_cell(args):
    root, reg, s, o = args
    torch.set_num_threads(1)
    d = root / "fits" / s / o
    d.mkdir(exist_ok=True, parents=True)
    mark = d / "complete.json"
    if mark.exists():
        checked_receipt(mark)
        return mark
    xs, targets, weights, roles, counts = training_bank(
        root, s, o, [t for t in reg["tasks"] if t["seed"] == s and t["partition"] == "fit"]
    )
    parent = net_from_checkpoint(Path(reg["prior"]) / "fits" / s / o / "three.pth", "three")
    results = {}
    files = []
    for k, arm in enumerate(ARMS):
        fit, pred = fit_ridge(xs, targets[:, k], weights)
        pos = pred[pred > 0]
        cuts = dict(zero=0.0, upper=float(np.quantile(pos, 0.75)) if len(pos) else 0.0, off=None)
        results[arm] = dict(fit=fit, cuts=cuts, examples=len(xs), fit_evidence={})
        for role in ("paired", "clean"):
            mask = roles == role
            y = targets[mask, k]
            w = weights[mask]
            p = pred[mask]
            results[arm]["fit_evidence"][role] = dict(
                count=len(y),
                positive=int(sum(y > 0)),
                negative=int(sum(y < 0)),
                zero=int(sum(y == 0)),
                weighted_cost_if_permitted=float(w @ (y * (p > 0)) / w.sum()),
                weighted_cost_if_all=float(w @ y / w.sum()),
            )
        for opt in OPTIONS:
            dest = graph(root, s, o, arm, opt).parent
            write_graph(
                reg["graphs"][s][o], dest, RenderedVeto(parent, fit, cuts[opt]).eval(), arm, opt
            )
            files.append(dest / "complete.json")
    f = d / "fit.json"
    registered(dict(arms=results, coverage=counts), f)
    receipt([f, *files], mark)
    return mark


def native_scores(wave, clean, rate):
    a, b = wave[WINDOW], clean[REFERENCE]
    v = scores(a, b, rate)[0]
    v["full_pcm_error_rms"] = float(np.sqrt(np.mean((a.astype("d") - b) ** 2)))
    return v


def calibration_case(args):
    root, reg, t, o = args
    s = t["seed"]
    d = root / "calibration" / s / o / t["slot"]
    d.mkdir(parents=True, exist_ok=True)
    mark = d / "complete.json"
    if mark.exists():
        checked_receipt(mark)
        return mark
    torch.set_num_threads(1)
    pair = read_pair(t)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "source.sxa"
        for role, pcm in pair.items():
            write_sxa(src, pcm, t["rate"])
            for arm in ARMS:
                for opt in OPTIONS:
                    w, _ = replay(
                        reg["binary"], str(graph(root, s, o, arm, opt)), src, POLICY, None
                    )
                    v = native_scores(w, pair["clean"], t["rate"])
                    rows.append(
                        dict(
                            source=t["source"],
                            case=t["slot"],
                            role=role,
                            path=arm + "/" + opt,
                            scores={k: v[k] for k in set(PRIMARY + CLEAN)},
                        )
                    )
    f = d / "scores.json"
    registered(rows, f)
    receipt([f], mark)
    return mark


def choose(cal, arm):
    by = defaultdict(lambda: defaultdict(list))
    for row in cal:
        for metric, v in row["scores"].items():
            by[row["path"], row["role"], metric][row["source"]].append(v)
    means = {
        opt: {
            role: {
                k: float(np.mean([np.mean(v) for v in by[arm + "/" + opt, role, k].values()]))
                for k in (PRIMARY if role == "paired" else CLEAN)
            }
            for role in ("paired", "clean")
        }
        for opt in OPTIONS
    }
    valid = [
        o for o in OPTIONS if all(means[o]["clean"][k] <= means["off"]["clean"][k] for k in CLEAN)
    ]
    selected = min(valid, key=lambda o: (means[o]["paired"][PRIMARY[0]], -OPTIONS.index(o)))
    return dict(means=means, eligible=valid, selected=selected)


def assess_case(args):
    root, reg, t, choices = args
    s, o = t["seed"], t["origin"]
    prior = Path(reg["prior"])
    rel = Path(s) / o / t["cohort"] / t["case"]
    d = root / "cases" / rel
    d.mkdir(parents=True, exist_ok=True)
    mark = d / "complete.json"
    if mark.exists():
        checked_receipt(mark)
        return mark
    torch.set_num_threads(1)
    checked_receipt(prior / "cases" / rel / "complete.json")
    old = read(prior / "cases" / rel / "scores.json")
    assert t == old["task"]
    rows = [
        v
        for v in old["rows"]
        if v["path"] in ("follow", "three", "same_mask", "two", "untreated", "identity")
        and v["stage"] in ("direct", "native", "raw")
    ]
    pair = {}
    for role, key in [("clean", "ref"), ("paired", "input")]:
        pcm, rate = read_sxa(t[key])
        assert rate == t["rate"]
        pair[role] = pcm[: HOPS * 128]
    parent = net_from_checkpoint(prior / "fits" / s / o / "three.pth", "three")
    fits = read(root / "fits" / s / o / "fit.json")["arms"]
    stats = {}
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        src = Path(tmp) / "input.sxa"
        for role, pcm in pair.items():
            write_sxa(src, pcm, rate)
            _, tr = replay(reg["binary"], t["graph"], src, "current", "stages")
            obs, base, patch = native_arrays(tr)
            if role == "clean":
                original = obs.copy()
            tensors = arrays_for_head(obs, base, tr)
            shape = patch.shape
            idx = parent.select(*tensors).numpy().reshape(shape)
            valid = patch >= 0
            for arm in ARMS:
                options = [("selected", choices[arm]["selected"]), ("zero", "zero")]
                cache = {}
                for name, opt in options:
                    if opt not in cache:
                        g = str(graph(root, s, o, arm, opt))
                        w, _ = replay(reg["binary"], g, src, POLICY, None)
                        _, st = replay(reg["binary"], g, src, "current", "stages")
                        pred = native_arrays(st)[1]
                        head = RenderedVeto(parent, fits[arm]["fit"], fits[arm]["cuts"][opt]).eval()
                        wanted, _ = head(*tensors)
                        expected = wanted.numpy().reshape(pred.shape)
                        expected[:80] = obs[:80]
                        np.testing.assert_allclose(pred, expected, atol=5e-5, rtol=1e-6)
                        np.testing.assert_array_equal(pred[:, :, 1], base[:, :, 1])
                        sel = head.select(*tensors).numpy().reshape(shape)
                        assert np.all((sel == idx) | ((idx == 2) & (sel == 1)))
                        z = {
                            "native": native_scores(w, pair["clean"], rate),
                            "raw": native_scores(raw_wave(st), pair["clean"], rate),
                            "direct": {"hf_magnitude_error_rms": direct_rms(pred, original, patch)},
                        }
                        cache[opt] = (
                            z,
                            dict(
                                opportunities=int(((idx == 2) & valid).sum()),
                                permitted=int(((sel == 2) & valid).sum()),
                                max_db=float(abs(expected[:, :, 0] - pred[:, :, 0]).max()),
                            ),
                        )
                    vals, st = cache[opt]
                    path = arm + "_" + name
                    stats[path + "/" + role] = st
                    rows.extend(
                        dict(role=role, stage=stage, path=path, scores=v)
                        for stage, v in vals.items()
                    )
    f = d / "scores.json"
    registered(dict(task=t, stats=stats, rows=rows), f)
    receipt([f], mark)
    return mark


def summarize(root, reg, markers):
    groups = defaultdict(list)
    stats = defaultdict(list)
    for mark in markers:
        v = read(mark.parent / "scores.json")
        t = v["task"]
        key = (t["seed"], t["origin"], t["cohort"])
        groups[key].extend(
            dict(
                source=t["source"],
                case=t["case"],
                path="/".join((r["path"], r["role"], r["stage"])),
                scores=r["scores"],
            )
            for r in v["rows"]
        )
        stats[key].append(v["stats"])
    files = []
    decisions = []
    for (s, o, co), rows in groups.items():
        comparisons = {}
        checks = {}
        for a, b in (
            [
                ("rendered_selected", b)
                for b in (
                    "direct_selected",
                    "three",
                    "same_mask",
                    "two",
                    "follow",
                    "untreated",
                    "identity",
                )
            ]
            + [("rendered_zero", b) for b in ("direct_zero", "same_mask", "three", "two")]
            + [("direct_selected", "same_mask")]
        ):
            for role in ("paired", "clean"):
                for stage in ("native", "raw", "direct"):
                    p1, p2 = [f"{p}/{role}/{stage}" for p in (a, b)]
                    if not any(v["path"] == p2 for v in rows):
                        continue
                    v = strict_paired_recordings(rows, p1, p2)
                    comparisons[f"{a}-vs-{b}/{role}/{stage}"] = v
                    if (
                        a == "rendered_selected"
                        and stage == "native"
                        and b in ("direct_selected", "three", "same_mask", "two")
                    ):
                        if role == "paired":
                            checks[b + "/" + role] = [
                                v[k]["mean_delta"] < 0 if i == 0 else v[k]["mean_delta"] <= 0
                                for i, k in enumerate(PRIMARY)
                            ]
                        elif b in ("direct_selected", "two"):
                            checks[b + "/" + role] = [v[k]["mean_delta"] <= 0 for k in CLEAN]
        activity = {
            k: {
                m: sum(row[k][m] for row in stats[s, o, co]) for m in ("opportunities", "permitted")
            }
            for k in stats[s, o, co][0]
        }
        decision = all(all(vals) for vals in checks.values())
        assert len(checks) == 6
        f = root / "assessment" / s / o / (co + ".json")
        f.parent.mkdir(parents=True, exist_ok=True)
        registered(
            dict(comparisons=comparisons, checks=checks, pass_joint=decision, activity=activity), f
        )
        files.append(f)
        decisions.append(dict(seed=s, origin=o, cohort=co, pass_joint=decision, checks=checks))
    f = root / "decision.json"
    registered(decisions, f)
    receipt(markers, root / "cases-complete.json")
    receipt([*files, f, root / "cases-complete.json", root / "frozen.json"], root / "complete.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["register", "fit", "calibrate", "review"])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    root = args.output.resolve()
    reg = read(root / "registration.json")
    if args.mode == "register":
        f = freeze_script(root, Path(__file__).name)
        return receipt([f, root / "registration.json"], root / "procedure.json")
    checked_receipt(root / "procedure.json")
    assert Path(__file__).resolve().parent == root / "procedures"
    cells = [(s, o) for s, gs in reg["graphs"].items() for o in gs]
    if args.mode == "fit":
        checked_receipt(root / "labels-complete.json")
        with ProcessPoolExecutor(args.workers) as pool:
            marks = list(pool.map(fit_cell, [(root, reg, s, o) for s, o in cells]))
        return receipt(
            [*marks, root / "procedure.json", root / "labels-complete.json"],
            root / "fit-complete.json",
        )
    if args.mode == "calibrate":
        checked_receipt(root / "fit-complete.json")
        tasks = [
            (root, reg, t, o)
            for t in reg["tasks"]
            if t["partition"] == "cal"
            for o in reg["graphs"][t["seed"]]
        ]
        with ProcessPoolExecutor(args.workers) as pool:
            marks = list(pool.map(calibration_case, tasks))
        decision = {}
        files = []
        for s, o in cells:
            rows = [
                r
                for t in reg["tasks"]
                if t["seed"] == s and t["partition"] == "cal"
                for r in read(root / "calibration" / s / o / t["slot"] / "scores.json")
            ]
            decision[s + "/" + o] = {a: choose(rows, a) for a in ARMS}
            for a in ARMS:
                for opt in {decision[s + "/" + o][a]["selected"], "zero"}:
                    files.append(graph(root, s, o, a, opt))
        f = root / "calibration.json"
        registered(decision, f)
        receipt(marks, root / "calibration-complete.json")
        return receipt(
            [f, *files, root / "calibration-complete.json", root / "fit-complete.json"],
            root / "frozen.json",
        )
    checked_receipt(root / "frozen.json")
    verify(reg["hashes"])
    checked_receipt(Path(reg["prior"]) / "frozen.json")
    choices = read(root / "calibration.json")
    with ProcessPoolExecutor(args.workers) as pool:
        marks = list(
            pool.map(
                assess_case,
                [(root, reg, t, choices[t["seed"] + "/" + t["origin"]]) for t in reg["evaluation"]],
            )
        )
    summarize(root, reg, marks)


if __name__ == "__main__":
    main()
