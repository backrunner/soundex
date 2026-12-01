"""P105 work-separated calibration of when and where to reverse a spectral correction."""

import argparse
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from evaluation.longform_review import digest
from evaluation.rendered_patch import (
    CLEAN,
    PRIMARY,
    direct_rms,
    linear,
    native_arrays,
    player,
)
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.rust_bridge import write_sxa
from models.bin_action import predictors
from models.pair_decisions import coordinates, fit_split, predict, ridge
from models.rendered_veto import fit_ridge
from scripts.audit_crossover_attribution import replay
from scripts.audit_fused_spectrum import snapshot
from scripts.audit_pair_choices import fit_heads, folder, gains, matched_pairs, sample_pairs
from scripts.audit_rendered_patch import raw_wave
from scripts.prepare_rendered_veto import read_pair
from scripts.review_bin_actions import arrays_for_head
from scripts.review_rendered_veto import OPTIONS, choose, native_scores
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import POLICY
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_signed_correction import inventory

ARMS = ("shared", "midpoint", "best", "chosen")
DESIGN = (
    "Primary candidate best: signed larger of two native utilities predicts whether to edit; "
    "signed half-difference predicts which member. Matched representation control midpoint predicts "
    "the mean member utility and permits if midpoint + absolute predicted half-difference exceeds "
    "the cutoff. Historical comparator shared refits P104's 17 slopes plus intercept. All deployed "
    "scores have exactly 18 supervised coefficients. Split arms use eight fixed pair mean inputs "
    "plus an intercept and nine signed member differences, ridge 0.01. Features and budgets "
    "fixed before scoring. Secondary chosen uses the utility of the member chosen by an inner "
    "work-disjoint ranker as its signed activity label. The three split arms share their final ranker. "
    "Use all 3497 P104 triples, identical outer folds, weighting, original HF+clean PCM labels. "
    "For each frozen fold head, calibrate zero, fit positive-score 75th percentile or block-all "
    "on all matched pairs of 20 P103 calibration crops per schedule. Their works are globally "
    "separate from P104 works. Minimize paired recording-mean native HF magnitude with both "
    "clean errors no higher than block-all. Freeze before out-of-fold review. Report selected and "
    "zero on all matchable pairs and on exact P104 sampled pairs. For each scope, best vs shared, "
    "midpoint and observing all: paired HF magnitude 95% upper bound below zero, shape-change and "
    "attack means no higher, clean HF magnitude and full PCM means no higher. All four cells in "
    "both scopes required for further evaluation. Chosen is a prespecified secondary contrast. "
    "Seed 71, 2000 paired recording bootstrap draws. Reused fit/calibration works, no fresh test "
    "or generator updates. Offline tape replay, direct spectra, raw overlap-add and actual Rust."
)


def prepare(root, parent):
    checked_receipt(parent / "evidence-complete.json")
    old = read(parent / "registration.json")
    verify(old["hashes"])
    p103 = Path(old["p103"])
    p = read(p103 / "registration.json")
    c = read(Path(read(Path(old["p102"]) / "registration.json")["p96"]) / "registration.json")
    if not inventory(c):
        raise ValueError("reserved catalog inventory changed")
    verify({k: c["hashes"][k] for k in c["evaluation_catalogs"]})
    cal = [t for t in p["tasks"] if t["partition"] == "cal"]
    assert len(cal) == 40 and not {t["work"] for t in cal} & set(old["folds"])
    root.mkdir(exist_ok=False, parents=True)
    snapshot(root)
    files = [
        parent / k
        for k in [
            "registration.json",
            "fits.json",
            "evidence-complete.json",
            "labels-complete.json",
            "joint-complete.json",
            "stages-v2/complete.json",
        ]
    ]
    files.extend([p103 / "registration.json", *(root / "source/training").rglob("*.py")])
    files.extend(Path(t[k]) for t in cal for k in ("input", "ref"))
    for t in old["tasks"]:
        for o in old["graphs"][t["seed"]]:
            d = folder(parent, t, o)
            for f in [
                d / "labels-complete.json",
                d / "joint-complete.json",
                parent / "stages-v2" / t["seed"] / o / t["slot"] / "complete.json",
            ]:
                checked_receipt(f)
                files.extend(map(Path, read(f)["files"]))
    assert all(f.is_file() for f in files)
    reg = dict(
        parent=str(parent),
        design=DESIGN,
        cal=cal,
        **{k: old[k] for k in ["tasks", "graphs", "folds", "binary", "p102"]},
        hashes={str(p): sha256_file(p) for p in set(files)},
    )
    registered(reg, root / "registration.json")


def weighted_arrays(blocks):
    crops = Counter((t["corpus"], role, t["work"]) for t, role, *_ in blocks)
    works = Counter((c, r) for c, r, _ in crops)
    weights = []
    for t, role, inv, _, _ in blocks:
        c = t["corpus"]
        mass = 0.4 if c == "music_library" else 0.1
        weights.append(inv / inv.sum() * mass / (works[c, role] * crops[c, role, t["work"]]))
    w = np.concatenate(weights)
    return (
        np.concatenate([v[3] for v in blocks]),
        np.concatenate([v[4] for v in blocks]),
        w / w.sum(),
    )


def train(root, reg):
    parent = Path(reg["parent"])
    history = read(parent / "fits.json")
    results = {}
    for s, origins in reg["graphs"].items():
        for o in origins:
            blocks = []
            for t in reg["tasks"]:
                if t["seed"] != s:
                    continue
                with np.load(folder(parent, t, o) / "labels.npz") as z:
                    for role in ("paired", "clean"):
                        inv = z[role + "_inverse"]
                        if len(inv):
                            blocks.append((t, role, inv, z[role + "_features"], gains(z, role)))
            for fold in range(4):
                key = f"{s}/{o}/{fold}"
                fit = [b for b in blocks if reg["folds"][b[0]["work"]] != fold]
                x, y, w = weighted_arrays(fit)
                common = fit_heads(x, y, w)["pair"]
                for k, v in common.items():
                    np.testing.assert_allclose(
                        v, history[key]["heads"]["pair"][k], rtol=1e-11, atol=1e-13
                    )
                inner_ids = np.repeat(
                    [reg["folds"][t["work"]] for t, *_ in fit], [len(v[2]) for v in fit]
                )
                rank_choice = np.full(len(y), -1)
                for inner in np.unique(inner_ids):
                    other = [b for b in fit if reg["folds"][b[0]["work"]] != inner]
                    xi, yi, wi = weighted_arrays(other)
                    norm, _ = fit_ridge(xi.reshape(-1, 17), yi.ravel(), np.repeat(wi / 2, 2))
                    _, di = coordinates(xi, norm)
                    coef = ridge(di, (yi[:, 1] - yi[:, 0]) / (2 * norm["target_scale"]), wi)
                    _, dx = coordinates(x[inner_ids == inner], norm)
                    rank_choice[inner_ids == inner] = dx @ coef > 0
                assert (rank_choice >= 0).all()
                heads = fit_split(x, y, w, common, rank_choice)
                cuts = {}
                for arm in ARMS:
                    act, _ = predict(x, common, heads.get(arm), arm)
                    positive = act[act > 0]
                    cuts[arm] = float(np.quantile(positive, 0.75)) if len(positive) else 0.0
                results[key] = dict(
                    common=common,
                    heads=heads,
                    upper=cuts,
                    training_works=sorted({b[0]["work"] for b in fit}),
                    pairs=len(x),
                    inner_rank_correct=int(np.sum(rank_choice == y.argmax(1))),
                    inner_rank_regret=float(w @ (y.max(1) - y[np.arange(len(y)), rank_choice])),
                )
    f = root / "models.json"
    registered(results, f)
    receipt([f, root / "registration.json"], root / "fit-complete.json")


def geometry(reg, t, o, role, src):
    _, tr = replay(reg["binary"], reg["graphs"][t["seed"]][o], src, "current", "stages")
    obs, p, patch = native_arrays(tr)
    f, cond, prop, mem = arrays_for_head(obs, p, tr)
    prev = torch.where(mem[:, -1:, None] > 0, mem[:, None, :129], f[:, 0])
    features = predictors(f, prop, prev, cond)[0].numpy().reshape(*patch.shape, 17)
    tapes = []
    for name in ["same_mask", "three"]:
        graph = Path(reg["p102"]) / "graphs" / t["seed"] / name / o / "diagnostic.onnx"
        _, tr = replay(reg["binary"], str(graph), src, "current", "stages")
        tapes.append(native_arrays(tr)[1])
    base, full = tapes
    np.testing.assert_array_equal(base[:, :, 1], full[:, :, 1])
    # Keep the exact multiplication order of the registered P104 sampler.
    sides = np.full(129, 2 / (256 * 96))
    sides[[0, -1]] /= 2
    power = np.where(patch >= 0, (linear(base[:, :, 0]) - linear(full[:, :, 0])) ** 2 * sides, 0)
    ids = matched_pairs(power, t["rate"])
    draws, _ = sample_pairs(ids, power, int(digest([104, t["seed"], o, t["slot"], role])[:12], 16))
    lookup = {tuple(row): i for i, row in enumerate(ids)}
    sparse = np.array([lookup[tuple(row)] for row in draws], dtype=int)
    h, c, a, b = ids.T
    idx = h[:, None], c[:, None], np.stack([a, b], axis=1)
    return obs, patch, base, ids, sparse, features[idx], full[:, :, 0][idx]


def actions(activity, side, option, upper):
    if option == "off":
        return np.zeros(len(side), np.int8)
    return np.where(activity > (upper if option == "upper" else 0), side + 1, 0).astype(np.int8)


def render_case(args):
    root, reg, t, o, mode = args
    cal = mode == "calibrate"
    d = root / mode / t["seed"] / o / t["slot"]
    d.mkdir(exist_ok=True, parents=True)
    mark = d / "complete.json"
    if mark.exists():
        checked_receipt(mark)
        return mark
    models = read(root / "models.json")
    choices = {} if cal else read(root / "choices.json")
    folds = range(4) if cal else [reg["folds"][t["work"]]]
    clips = read_pair(t)
    rows = []
    details = {}
    parent = Path(reg["parent"])
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        src, graph = Path(tmp) / "in.sxa", Path(tmp) / "tape.onnx"
        for role, pcm in clips.items():
            write_sxa(src, pcm, t["rate"])
            obs, patch, base, ids, sparse, x, reverse = geometry(reg, t, o, role, src)
            if role == "clean":
                original = obs
            cache = {}
            if not cal:
                with np.load(folder(parent, t, o) / "labels.npz") as z:
                    for k, v in [
                        ("ids", ids[sparse]),
                        ("features", x[sparse]),
                        ("reverse", reverse[sparse]),
                        ("base", base),
                    ]:
                        np.testing.assert_array_equal(z[role + "_" + k], v)
            for fold in folds:
                key = f"{t['seed']}/{o}/{fold}"
                m = models[key]
                assert t["work"] not in m["training_works"]
                for arm in ARMS:
                    activity, side = predict(x, m["common"], m["heads"].get(arm), arm)
                    rules = (
                        {opt: opt for opt in OPTIONS}
                        if cal
                        else dict(selected=choices[key][arm]["selected"], zero="zero")
                    )
                    for path, opt in rules.items():
                        act = actions(activity, side, opt, m["upper"][arm])
                        for scope in ["all"] if cal else ["all", "sample"]:
                            decision = act
                            if scope == "sample":
                                decision = np.zeros_like(act)
                                decision[sparse] = act[sparse]
                            token = decision.tobytes()
                            if token not in cache:
                                ix = np.flatnonzero(decision)
                                h, c, a, b = ids[ix].T
                                which = decision[ix] - 1
                                tape = base.copy()
                                tape[h, c, 0, np.where(which, b, a)] = reverse[ix, which]
                                graph.write_bytes(player(tape))
                                wave, _ = replay(reg["binary"], str(graph), src, POLICY, None)
                                scores = native_scores(wave, clips["clean"], t["rate"])
                                vals = dict(native=scores)
                                if not cal:
                                    _, tr = replay(
                                        reg["binary"], str(graph), src, "current", "stages"
                                    )
                                    vals.update(
                                        raw=native_scores(raw_wave(tr), clips["clean"], t["rate"]),
                                        direct=dict(
                                            editable_hf_rms=direct_rms(tape, original, patch)
                                        ),
                                    )
                                cache[token] = vals
                            for stage, scores in cache[token].items():
                                if cal:
                                    scores = {k: scores[k] for k in set(PRIMARY + CLEAN)}
                                rows.append(
                                    dict(
                                        fold=fold,
                                        scope=scope,
                                        stage=stage,
                                        path=arm + "/" + path,
                                        role=role,
                                        source=t["source"],
                                        case=t["slot"],
                                        scores=scores,
                                    )
                                )
                            if not cal:
                                details[f"{role}/{arm}/{path}/{scope}"] = dict(
                                    eligible=len(ids) if scope == "all" else len(sparse),
                                    edits=int(np.count_nonzero(decision)),
                                    sampled_actions=decision[sparse].tolist(),
                                )
    f = d / "scores.json"
    registered(dict(rows=rows, details=details), f)
    receipt([f], mark)
    return mark


def aggregate(root, reg, marks, cal):
    rows = defaultdict(list)
    for f in marks:
        checked_receipt(f)
        cell = f.parent.parent.parent.name + "/" + f.parent.parent.name
        for row in read(f.parent / "scores.json")["rows"]:
            rows[cell].append(row)
    if cal:
        result = {}
        for cell, recs in rows.items():
            for fold in range(4):
                block = [r for r in recs if r["fold"] == fold]
                result[cell + "/" + str(fold)] = {arm: choose(block, arm) for arm in ARMS}
        f = root / "choices.json"
        registered(result, f)
        receipt([f, root / "fit-complete.json", *marks], root / "frozen.json")
        return
    outputs = []
    for cell, recs in rows.items():
        s, o = cell.split("/")
        for t in reg["tasks"]:
            if t["seed"] != s:
                continue
            baseline = read(Path(reg["parent"]) / "stages-v2" / s / o / t["slot"] / "paths.json")
            for r in baseline["rows"]:
                arm, stage = r["path"].split("/")
                if arm not in ("off", "untreated", "identity", "p97"):
                    continue
                for scope in ("all", "sample"):
                    recs.append(
                        dict(
                            scope=scope,
                            stage=stage,
                            role=r["role"],
                            case=t["slot"],
                            source=t["source"],
                            path=arm,
                            scores=r["scores"],
                        )
                    )
        result = {}
        passed = {}
        for scope in ("all", "sample"):
            for setting in ("selected", "zero"):
                for role in ("paired", "clean"):
                    for stage in ("native", "raw", "direct"):
                        block = [
                            r
                            for r in recs
                            if (r["scope"], r["stage"], r["role"]) == (scope, stage, role)
                        ]
                        for arm in ("best", "chosen", "midpoint", "shared"):
                            peers = {
                                "best": ["off", "midpoint", "shared", "chosen"],
                                "chosen": ["off", "midpoint", "shared"],
                                "midpoint": ["off", "shared"],
                                "shared": ["off"],
                            }[arm]
                            if stage == "native" and setting == "selected" and arm == "best":
                                peers.extend(["untreated", "identity", "p97"])
                            for peer in peers:
                                b = peer + "/" + setting if peer in ARMS else peer
                                k = "/".join((scope, setting, role, stage, arm, peer))
                                result[k] = strict_paired_recordings(block, arm + "/" + setting, b)
            passed[scope] = {}
            for arm in ["best", "chosen"]:
                passed[scope][arm] = True
                for peer in ["off", "shared", "midpoint"]:
                    for role, metrics in [("paired", PRIMARY), ("clean", CLEAN)]:
                        v = result[f"{scope}/selected/{role}/native/{arm}/{peer}"]
                        for k in metrics:
                            z = v[k]
                            passed[scope][arm] &= bool(
                                not z["undefined_sources"] and z["mean_delta"] <= 0
                            )
                        if role == "paired":
                            passed[scope][arm] &= v[PRIMARY[0]]["paired_source_bootstrap_95"][1] < 0
        f = root / "assessment" / s / (o + ".json")
        f.parent.mkdir(exist_ok=True, parents=True)
        registered(dict(gates=passed, comparisons=result), f)
        outputs.append(f)
    receipt([*outputs, *marks, root / "frozen.json"], root / "complete.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "fit", "calibrate", "review"])
    ap.add_argument("--parent", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    root = args.output.resolve()
    if args.mode == "prepare":
        return prepare(root, args.parent.resolve())
    assert Path(__file__).resolve().parents[1] == root / "source/training"
    reg = read(root / "registration.json")
    verify(reg["hashes"])
    if args.mode == "fit":
        return train(root, reg)
    cal = args.mode == "calibrate"
    checked_receipt(root / ("fit-complete.json" if cal else "frozen.json"))
    tasks = [
        (root, reg, t, o, args.mode)
        for t in reg["cal" if cal else "tasks"]
        for o in reg["graphs"][t["seed"]]
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        marks = list(pool.map(render_case, tasks))
    assert len(set(marks)) == len(tasks)
    aggregate(root, reg, marks, cal)


if __name__ == "__main__":
    main()
