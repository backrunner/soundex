"""P104 fit-work study of observing both bins versus reversing one matched bin."""

import argparse
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from evaluation.longform_review import digest
from evaluation.rendered_patch import CLEAN, HOPS, PRIMARY, linear, native_arrays, player
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.rust_bridge import write_sxa
from models.bin_action import predictors
from models.fused_spectrum import BURN
from models.rendered_veto import fit_ridge
from scripts.audit_crossover_attribution import replay
from scripts.audit_fused_spectrum import snapshot
from scripts.prepare_rendered_veto import hf_power, read_pair
from scripts.review_bin_actions import arrays_for_head
from scripts.review_rendered_veto import native_scores
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import POLICY
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_signed_correction import inventory

DESIGN = (
    "Use only the 80 P103 fit crops per schedule, each at both frozen origins and both roles. "
    "Same hop, channel, and frequency interval with boundaries 12/16 kHz. Greedily match adjacent "
    "nonzero reversal edit powers within 5%, as in P103. Sample up to two pairs without replacement "
    "per quartile of mean edit power per crop and role, retain empty crops. Measure O, left-only "
    "and right-only through Rust on the identical all-O background. Paired utility is reduction in "
    "mean calibrated HF error power across 512/2048/8192; on clean add full PCM error power benefit. "
    "Rerender all sampled decisions together for off, reference-assisted forced/optional, and "
    "both learned optional policies. Ties favor O then the lower-power member. Compare fit-only "
    "work-disjoint four-fold predictions. Same weighted regularized 17-feature scalar ridge "
    "in both arms; pair arm adds half the weighted squared difference-of-gains residual. "
    "Ridge 0.01. Fixed zero operating point. No calibration or development recordings and no "
    "generator updates. Weights: 4:1 music/speech, equal role, equal represented work then crop, "
    "inverse sampling within crop. Renormalize represented mass if a fold lacks a stratum. Keep full per-case protocol-v2 native scores and original "
    "per-bin magnitude targets. Bootstrap 2,000 paired recording means, seed 71. "
    "Headroom requires all four cells: optional vs off AND vs best forced paired HF RMS upper "
    "95% bound below zero, shape-change and attack means no higher than off, both clean means "
    "no higher than off. To advance beyond fit works also require the pair-trained path to improve "
    "paired HF RMS (upper bound <0) vs both scalar and off in each cell, other two paired means "
    "and both clean means no higher vs both. These gates concern fit-work feasibility only."
)


def matched_pairs(power, rate):
    """Disjoint same-hop, same-band pairs, indexed by hop, channel, weaker bin, stronger bin."""
    bands = np.searchsorted([12000, 16000], np.arange(129) * rate / 256, side="right")
    pairs = []
    for hop, channel in zip(*np.where(power.any(axis=-1)), strict=True):
        row = power[hop, channel]
        for band in range(3):
            ix = np.flatnonzero((row > 0) & (bands == band))
            ix = ix[np.argsort(row[ix], kind="stable")]
            i = 0
            while i + 1 < len(ix):
                left, right = ix[i : i + 2]
                if row[right] <= 1.05 * row[left]:
                    pairs.append((hop, channel, left, right))
                    i += 2
                else:
                    i += 1
    return np.asarray(pairs, dtype=int).reshape(-1, 4)


def sample_pairs(pairs, power, seed):
    h, c, a, b = pairs.T
    order = np.argsort(power[h, c, a] + power[h, c, b], kind="stable")
    rng = np.random.default_rng(seed)
    draws, inverse = [], []
    for group in np.array_split(order, 4):
        n = min(2, len(group))
        if n:
            draws.extend(rng.choice(group, n, replace=False))
            inverse.extend([len(group) / n] * n)
    return pairs[np.asarray(draws, dtype=int)], np.array(inverse)


def prepare(root, parent):
    checked_receipt(parent / "evidence-complete.json")
    old = read(parent / "registration.json")
    prev = read(Path(old["prior"]) / "registration.json")
    verify(old["hashes"])
    verify(prev["hashes"])
    c = read(Path(prev["p96"]) / "registration.json")
    if not inventory(c):
        raise ValueError("reserved source inventory changed")
    verify({p: c["hashes"][p] for p in c["evaluation_catalogs"]})
    tasks = [t for t in old["tasks"] if t["partition"] == "fit"]
    assert len(tasks) == 160 and not {t["work"] for t in tasks} & {
        t["work"] for t in old["tasks"] if t["partition"] == "cal"
    }
    assert not {t["source"] for t in tasks} & set(prev["panel_sources"])
    folds = {}
    for corpus in sorted({t["corpus"] for t in tasks}):
        works = {t["work"] for t in tasks if t["corpus"] == corpus}
        folds.update(
            {w: i % 4 for i, w in enumerate(sorted(works, key=lambda w: digest([104, w])))}
        )
    root.mkdir(parents=True, exist_ok=False)
    snapshot(root)
    files = {
        Path(__file__).resolve(),
        parent / "registration.json",
        parent / "evidence-complete.json",
        parent / "coverage.json",
        Path(old["binary"]),
        *map(Path, prev["hashes"]),
        *(root / "source/training").rglob("*.py"),
    }
    for t in tasks:
        files.update(Path(t[k]) for k in ("input", "ref"))
        for o, g in old["graphs"][t["seed"]].items():
            files.add(Path(g))
            for a in ("same_mask", "three"):
                q = Path(old["prior"]) / "graphs" / t["seed"] / a / o
                checked_receipt(q / "complete.json")
                files.add(q / "diagnostic.onnx")
    reg = dict(
        design=DESIGN,
        tasks=tasks,
        folds=folds,
        graphs=old["graphs"],
        binary=old["binary"],
        p102=old["prior"],
        p103=str(parent),
        hashes={str(p): sha256_file(p) for p in sorted(files)},
    )
    registered(reg, root / "registration.json")


def folder(root, t, o):
    return root / "cases" / t["seed"] / o / t["slot"]


def label_case(args):
    root, reg, t, o = args
    d = folder(root, t, o)
    d.mkdir(exist_ok=True, parents=True)
    mark = d / "labels-complete.json"
    if mark.exists():
        checked_receipt(mark)
        return mark
    torch.set_num_threads(1)
    clips = read_pair(t)
    arrays = {}
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        src, g = Path(tmp) / "in.sxa", Path(tmp) / "tape.onnx"
        for role in ("clean", "paired"):
            write_sxa(src, clips[role], t["rate"])
            _, trace = replay(reg["binary"], reg["graphs"][t["seed"]][o], src, "current", "stages")
            obs, proposal, patch = native_arrays(trace)
            if role == "clean":
                original = linear(obs[:, :, 0])
            f, cond, p, m = arrays_for_head(obs, proposal, trace)
            prev = torch.where(m[:, -1:, None] > 0, m[:, None, :129], f[:, 0])
            x = predictors(f, p, prev, cond)[0].numpy().reshape(*patch.shape, 17)
            tapes = []
            for arm in ("same_mask", "three"):
                graph = Path(reg["p102"]) / "graphs" / t["seed"] / arm / o / "diagnostic.onnx"
                _, trace = replay(reg["binary"], str(graph), src, "current", "stages")
                tapes.append(native_arrays(trace)[1])
            base, full = tapes
            np.testing.assert_array_equal(base[:, :, 1], full[:, :, 1])
            a, b = linear(base[:, :, 0]), linear(full[:, :, 0])
            factors = np.full(129, 2 / (256 * 96))
            factors[[0, -1]] /= 2
            power = np.where(patch >= 0, (a - b) ** 2 * factors, 0)
            population = matched_pairs(power, t["rate"])
            ids, inv = sample_pairs(
                population, power, int(digest([104, t["seed"], o, t["slot"], role])[:12], 16)
            )
            g.write_bytes(player(base))
            wave, _ = replay(reg["binary"], str(g), src, POLICY, None)
            zero = np.asarray(hf_power(wave, clips["clean"], t["rate"]))
            costs = np.empty((len(ids), 2, 2))
            for i, (hop, ch, k, right_bin) in enumerate(ids):
                for j, bin_id in enumerate((k, right_bin)):
                    tape = base.copy()
                    tape[hop, ch, 0, bin_id] = full[hop, ch, 0, bin_id]
                    g.write_bytes(player(tape))
                    wave, _ = replay(reg["binary"], str(g), src, POLICY, None)
                    costs[i, j] = hf_power(wave, clips["clean"], t["rate"])
            h, c, k, right_bin = ids.T
            idx = h[:, None], c[:, None], np.stack([k, right_bin], 1)
            direct = (
                (a[idx] - b[idx])
                * (a[idx] + b[idx] - 2 * original[idx])
                * factors[idx[2]]
                / (HOPS - 1 - BURN)
            )
            data = dict(
                base=base,
                ids=ids,
                reverse=full[:, :, 0][idx],
                features=x[idx],
                costs=costs,
                zero=zero,
                direct_gain=direct,
                power=power[idx],
                population=len(population),
                inverse=inv,
                movable=np.count_nonzero(power),
            )
            arrays.update({f"{role}_{k}": v for k, v in data.items()})
    f = d / "labels.npz"
    np.savez_compressed(f, **arrays)
    receipt([f], mark)
    return mark


def gains(z, role):
    delta = z[role + "_zero"] - z[role + "_costs"]
    return delta[:, :, 0] + (delta[:, :, 1] if role == "clean" else 0)


def fit_heads(x, y, w):
    """Identical marginal objective and penalty; pair arm adds a signed margin loss."""
    w = w / w.sum()
    scalar, _ = fit_ridge(x.reshape(-1, 17), y.ravel(), np.repeat(w / 2, 2))
    design = np.concatenate(
        ((x - scalar["center"]) / scalar["scale"], np.ones((*y.shape, 1))), axis=-1
    )
    flat = design.reshape(-1, 18)
    fw = np.repeat(w / 2, 2)
    h = flat.T @ (flat * fw[:, None]) + np.diag([0.01] * 17 + [0])
    yn = y / scalar["target_scale"]
    rhs = flat.T @ (fw * yn.ravel())
    np.testing.assert_allclose(h @ scalar["coef"], rhs, atol=1e-10)
    dx = design[:, 1] - design[:, 0]
    h += 0.5 * dx.T @ (w[:, None] * dx)
    rhs += 0.5 * dx.T @ (w * (yn[:, 1] - yn[:, 0]))
    coef = np.linalg.solve(h, rhs)
    np.testing.assert_allclose(h @ coef, rhs, atol=1e-10)
    return dict(scalar=scalar, pair={**scalar, "coef": coef.tolist()})


def fit_folds(root, reg):
    results = {}
    for s, origins in reg["graphs"].items():
        for o in origins:
            blocks = []
            for t in reg["tasks"]:
                if t["seed"] != s:
                    continue
                with np.load(folder(root, t, o) / "labels.npz") as z:
                    for role in ("paired", "clean"):
                        inv = z[role + "_inverse"]
                        if len(inv):
                            blocks.append((t, role, inv, z[role + "_features"], gains(z, role)))
            for fold in range(4):
                train = [v for v in blocks if reg["folds"][v[0]["work"]] != fold]
                crops = Counter((t["corpus"], r, t["work"]) for t, r, *_ in train)
                works = Counter((c, r) for c, r, _ in crops)
                weights = []
                for t, r, inv, _, _ in train:
                    c = t["corpus"]
                    mass = 0.4 if c == "music_library" else 0.1
                    weights.append(inv / inv.sum() * mass / (works[c, r] * crops[c, r, t["work"]]))
                w = np.concatenate(weights)
                # A corpus-role stratum with no eligible pair cannot supply supervision.
                w /= w.sum()
                heads = fit_heads(
                    np.concatenate([v[3] for v in train]), np.concatenate([v[4] for v in train]), w
                )
                results[f"{s}/{o}/{fold}"] = dict(
                    heads=heads,
                    training_works=sorted({t["work"] for t, *_ in train}),
                    training_pairs=len(w),
                    represented_strata=sorted([list(k) for k in works]),
                )
    f = root / "fits.json"
    registered(results, f)
    receipt([root / "labels-complete.json", root / "registration.json", f], root / "frozen.json")


def choices(scores, optional):
    actions = scores.argmax(axis=1) + 1
    return np.where(scores.max(axis=1) > 0, actions, 0) if optional else actions


def joint_case(args):
    root, reg, t, o = args
    d = folder(root, t, o)
    mark = d / "joint-complete.json"
    if mark.exists():
        checked_receipt(mark)
        return mark
    torch.set_num_threads(1)
    result = {}
    clips = read_pair(t)
    fit = read(root / "fits.json")[f"{t['seed']}/{o}/{reg['folds'][t['work']]}"]
    assert t["work"] not in fit["training_works"]
    with tempfile.TemporaryDirectory() as tmp, np.load(d / "labels.npz") as z:
        src, g = Path(tmp) / "in.sxa", Path(tmp) / "tape.onnx"
        for role, pcm in clips.items():
            write_sxa(src, pcm, t["rate"])
            ids = z[role + "_ids"]
            utility = gains(z, role)
            acts = dict(
                off=np.zeros(len(ids), int),
                forced=choices(utility, False),
                optional=choices(utility, True),
            )
            for arm, head in fit["heads"].items():
                x = (z[role + "_features"] - head["center"]) / head["scale"]
                acts[arm] = choices(x @ head["coef"][:-1] + head["coef"][-1], True)
            paths = {}
            cache = {}
            for arm, action in acts.items():
                key = action.tobytes()
                if key not in cache:
                    tape = z[role + "_base"].copy()
                    ix = np.flatnonzero(action)
                    h, c, k, right_bin = ids[ix].T
                    side = action[ix] - 1
                    tape[h, c, 0, np.where(side, right_bin, k)] = z[role + "_reverse"][ix, side]
                    g.write_bytes(player(tape))
                    w, _ = replay(reg["binary"], str(g), src, POLICY, None)
                    scores = native_scores(w, clips["clean"], t["rate"])
                    hf, pcm_power = hf_power(w, clips["clean"], t["rate"])
                    scores.update(hf_power=hf, pcm_power=pcm_power)
                    if arm == "off":
                        np.testing.assert_array_equal([hf, pcm_power], z[role + "_zero"])
                    cache[key] = scores
                paths[arm] = dict(action=action.tolist(), scores=cache[key])
            result[role] = dict(
                paths=paths, sampled=len(ids), population=int(z[role + "_population"])
            )
    f = d / "joint.json"
    registered(result, f)
    receipt([d / "labels-complete.json", f], mark)
    return mark


def summarize(root, reg):
    out = {}
    for s, origins in reg["graphs"].items():
        for o in origins:
            cell = {}
            for role in ("clean", "paired"):
                rows = []
                counts = Counter()
                for t in reg["tasks"]:
                    if t["seed"] != s:
                        continue
                    v = read(folder(root, t, o) / "joint.json")[role]
                    counts.update({k: v[k] for k in ("population", "sampled")})
                    for arm, p in v["paths"].items():
                        counts[arm] += np.count_nonzero(p["action"])
                        rows.append(
                            dict(source=t["source"], case=t["slot"], path=arm, scores=p["scores"])
                        )
                contrasts = {
                    f"{a}/{b}": strict_paired_recordings(rows, a, b)
                    for a, b in [
                        ("optional", "off"),
                        ("optional", "forced"),
                        ("forced", "off"),
                        ("pair", "scalar"),
                        ("pair", "off"),
                        ("scalar", "off"),
                    ]
                }
                cell[role] = dict(
                    counts={k: int(v) for k, v in counts.items()}, contrasts=contrasts
                )

            def passes(cell, arm, comparators, mag_references):
                for b in comparators:
                    for role, metrics in [("paired", PRIMARY), ("clean", CLEAN)]:
                        for k in metrics:
                            z = cell[role]["contrasts"][f"{arm}/{b}"][k]
                            if z["undefined_sources"] or z["mean_delta"] > 0:
                                return False
                return all(
                    cell["paired"]["contrasts"][f"{arm}/{b}"][PRIMARY[0]][
                        "paired_source_bootstrap_95"
                    ][1]
                    < 0
                    for b in mag_references
                )

            cell["headroom"] = passes(cell, "optional", ["off"], ["forced", "off"])
            cell["learning"] = passes(cell, "pair", ["off", "scalar"], ["scalar", "off"])
            out[f"{s}/{o}"] = cell
    f = root / "assessment.json"
    registered(out, f)
    receipt([f, root / "joint-complete.json", root / "frozen.json"], root / "complete.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "label", "fit", "joint"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.mode == "prepare":
        return prepare(root, args.parent.resolve())
    assert Path(__file__).resolve().parents[1] == root / "source/training"
    reg = read(root / "registration.json")
    verify(reg["hashes"])
    jobs = [(root, reg, t, o) for t in reg["tasks"] for o in reg["graphs"][t["seed"]]]
    if args.mode == "fit":
        checked_receipt(root / "labels-complete.json")
        return fit_folds(root, reg)
    fn = label_case if args.mode == "label" else joint_case
    if args.mode == "joint":
        checked_receipt(root / "frozen.json")
    with ProcessPoolExecutor(args.workers) as pool:
        markers = list(pool.map(fn, jobs, chunksize=2))
    assert len(set(markers)) == len(jobs) == 320
    receipt(
        markers, root / ("labels-complete.json" if args.mode == "label" else "joint-complete.json")
    )
    if args.mode == "joint":
        summarize(root, reg)


if __name__ == "__main__":
    main()
