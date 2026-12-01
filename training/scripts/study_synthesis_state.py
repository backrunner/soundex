"""P106 pre-edit Rust state for ranking matched reversals at a frozen edit budget."""

import argparse
import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from evaluation.adapter_runtime import environment
from evaluation.longform_review import digest
from evaluation.rendered_patch import CLEAN, HOPS, PRIMARY, direct_rms, linear, player
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.rust_bridge import read_sxa, write_sxa
from models.pair_decisions import RANKING, predict, ridge
from scripts.audit_crossover_attribution import replay
from scripts.audit_fused_spectrum import snapshot
from scripts.audit_pair_choices import gains
from scripts.audit_rendered_patch import raw_wave
from scripts.prepare_rendered_veto import read_pair
from scripts.review_rendered_veto import choose, native_scores
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import POLICY
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_signed_correction import inventory
from scripts.study_pair_decisions import geometry, weighted_arrays

# 0..16 are P104 features. 17 is the Rust phase blend weight. 18/19 are
# aligned real/imaginary components of the previous windowed overlap numerator.
COLUMNS = {
    "old": RANKING,
    "weight": (*RANKING[:-1], 17),
    "overlap": tuple(18 if k == 7 else 19 if k == 8 else k for k in RANKING),
    "both": tuple({7: 18, 8: 19, 16: 17}.get(k, k) for k in RANKING),
}
DESIGN = (
    "Retain the P105 chosen-member activity head and its fixed zero or upper fit cutoff. Fit nine "
    "rank coefficients to the P104 native signed half-utility difference under the same folds, "
    "weights, target units and ridge. Four rankers: original, phase weight replacing phase sine, "
    "pending overlap cosine/sine replacing the two local contrasts, both substitutions. Eighteen "
    "deployed supervised coefficients including activity in every arm. Native magnitude coefficient "
    "equals one on all of these localized reversal opportunities. Query actual pre-edit phase weight "
    "and the 256-point DFT of the actual pending 128-sample OLA numerator followed by zeros. Rotate "
    "by minus the current fused phase, divide by tail-bin magnitude plus 1e-10 in FFT amplitude. "
    "Phase depends only on the observed and proposed phase plus detector weight. Train on the all-O "
    "background used to generate the labels. Each active native evaluation follows its own edits. "
    "Compare all eligible pairs with the exact same zero-threshold activity decisions, same count "
    "per hop and alternative edit powers within 5% per pair. Include the mean metric of four seeded "
    "random choices and their complements, observe all, and zero on the original sampled pairs. "
    "Calibrate both and old with zero/upper/off on the P103 calibration works under the P105 clean "
    "HF and PCM constraints. Freeze before out-of-fold scoring. For each of four cells require full "
    "active native HF magnitude recording 95% upper bound below zero vs old, random and off; "
    "paired shape-change/attack and clean HF/full PCM means no higher vs each. For advancement "
    "also require calibrated both vs calibrated old and off under the same tests. Source-mean "
    "bootstrap 2000 seed 71. All works exposed. No new generator, physical device or listener test."
)


def prepare(root, parent, binary):
    checked_receipt(parent / "evidence-complete.json")
    old = read(parent / "registration.json")
    verify(old["hashes"])
    prev = read(Path(old["parent"]) / "registration.json")
    verify(prev["hashes"])
    c = read(Path(read(Path(old["p102"]) / "registration.json")["p96"]) / "registration.json")
    if not inventory(c):
        raise ValueError("reserved catalog inventory changed")
    verify({k: c["hashes"][k] for k in c["evaluation_catalogs"]})
    assert not set(old["folds"]) & {t["work"] for t in old["cal"]}
    root.mkdir(parents=True, exist_ok=False)
    snapshot(root)
    exe = root / "soundex-context-replay"
    shutil.copy2(binary, exe)
    repo = Path(__file__).resolve().parents[2]
    rust = root / "rust"
    for p in [
        repo / "Cargo.lock",
        repo / "Cargo.toml",
        *(repo / "crates").rglob("*.rs"),
        *(repo / "crates").rglob("Cargo.toml"),
    ]:
        dest = rust / p.relative_to(repo)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    paths = [
        parent / k
        for k in ["registration.json", "models.json", "frozen.json", "evidence-complete.json"]
    ]
    paths.extend(
        [
            exe,
            *(root / "source/training").rglob("*.py"),
            *(f for f in rust.rglob("*") if f.is_file()),
        ]
    )
    reg = dict(
        old,
        design=DESIGN,
        p105=str(parent),
        probe=str(exe),
        hashes={**prev["hashes"], **old["hashes"], **{str(p): sha256_file(p) for p in paths}},
    )
    registered(reg, root / "registration.json")


def probe(reg, src, graph, ids, reverse, static, slope, edit):
    # A plan provides only current-hop proposals. The native stream supplies its own history.
    channels = read_sxa(src)[0].shape[1]
    plan = [[[] for _ in range(channels)] for _ in range(HOPS)]
    for (h, c, a, b), (ra, rb), v in zip(ids, reverse, static, strict=True):
        plan[h][c].append([int(a), int(b), float(ra), float(rb), float(v)])
    d = src.parent
    f = d / "plan.json"
    f.write_text(json.dumps([edit, list(slope), plan], allow_nan=False))
    meta = d / "native.json"
    pcm = d / "out.sxa"
    cp = subprocess.run(
        [reg["probe"], str(graph), str(src), str(pcm), str(meta), "1"],
        capture_output=True,
        text=True,
        env={
            **environment(),
            "SOUNDEX_DIAGNOSTIC_FUSION": POLICY,
            "SOUNDEX_DIAGNOSTIC_PAIR_PLAN": str(f),
        },
    )
    if cp.returncode:
        raise RuntimeError(cp.stderr)
    report = read(meta)
    rows = np.asarray(report["pre_edit_pairs"], dtype=float).reshape(-1, 11)
    np.testing.assert_array_equal(rows[:, :4], ids)
    assert (
        report["finite"] and report["lookahead_samples"] == 0 and report["dsp_delay_samples"] == 128
    )
    return read_sxa(pcm)[0], rows[:, 4:10].reshape(-1, 2, 3), rows[:, 10].astype(int)


def independent_state(tr, base, ids, values, rate):
    """Reconstruct the localized previous emitted frame from the independent frozen executable."""
    ds = [row["dsp"] for row in tr["traces"]]

    def field(name):
        return np.asarray([[v[name] for v in hop] for hop in ds], dtype="f")

    w = field("magnitude_weights")
    phase = field("fused_phase").astype(float)
    db = field("fused_db")
    active = field("active").astype(bool)
    hz = np.arange(129) * rate / 256
    local = active[..., None] & (hz >= 8000) & (w < 1)
    mag = linear(np.where(local, base[:, :, 0], db))
    wave = np.fft.irfft(mag * np.exp(1j * phase), n=256) * np.hanning(257)[:-1]
    tail = np.zeros_like(wave)
    tail[1:, :, :128] = wave[:-1, :, 128:]
    fft = np.fft.rfft(tail)
    h, c, a, b = ids.T
    idx = h[:, None], c[:, None], np.stack([a, b], 1)
    np.testing.assert_array_equal(values[:, :, 0], w[idx])
    np.testing.assert_array_equal(w[idx], field("phase_weights")[idx])
    ph = fft[idx]
    aligned = ph * np.exp(-1j * phase[idx]) / (abs(ph) + 1e-10)
    errors = abs(aligned - (values[:, :, 1] + 1j * values[:, :, 2]))
    # Low-level residual cancellation in f32 IFFT makes phase poorly conditioned.
    prev_peak = mag[np.maximum(h - 1, 0), c].max(1)
    resolved = abs(ph) > np.maximum(1e-9, prev_peak[:, None] * 1e-4)
    worst = float(errors[resolved].max(initial=0))
    if worst > 0.03:
        raise ValueError(f"prior-overlap reference mismatch {worst}")
    return dict(
        bins=errors.size,
        resolved=int(resolved.sum()),
        max_resolved=worst,
        max_all=float(errors.max(initial=0)),
    )


def path(root, t, o):
    return root / "bank" / t["partition"] / t["seed"] / o / t["slot"]


def extract(args):
    root, reg, t, o = args
    d = path(root, t, o)
    d.mkdir(exist_ok=True, parents=True)
    mark = d / "complete.json"
    if mark.exists():
        checked_receipt(mark)
        return mark
    torch.set_num_threads(1)
    clips = read_pair(t)
    saved = {}
    checks = {}
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        src, g = Path(tmp) / "in.sxa", Path(tmp) / "tape.onnx"
        for role, pcm in clips.items():
            write_sxa(src, pcm, t["rate"])
            obs, patch, base, ids, sparse, x, rev = geometry(reg, t, o, role, src)
            if role == "clean":
                saved["original"] = obs
            g.write_bytes(player(base))
            wave, extra, action = probe(reg, src, g, ids, rev, np.zeros(len(ids)), [0.0] * 3, False)
            same = Path(reg["p102"]) / "graphs" / t["seed"] / "same_mask" / o / "diagnostic.onnx"
            off, _ = replay(reg["binary"], str(same), src, POLICY, None)
            np.testing.assert_array_equal(wave, off)
            assert not action.any()
            _, tr = replay(reg["binary"], str(same), src, "current", "stages")
            checks[role] = independent_state(tr, base, ids, extra, t["rate"])
            if t["partition"] == "fit":
                with np.load(
                    Path(reg["parent"]) / "cases" / t["seed"] / o / t["slot"] / "labels.npz"
                ) as labels:
                    for key, v in [
                        ("ids", ids[sparse]),
                        ("base", base),
                        ("features", x[sparse]),
                        ("reverse", rev[sparse]),
                    ]:
                        np.testing.assert_array_equal(labels[role + "_" + key], v)
            data = dict(
                base=base, ids=ids, sparse=sparse, x=x, extra=extra, reverse=rev, patch=patch
            )
            saved.update({role + "_" + k: v for k, v in data.items()})
    np.savez_compressed(d / "data.npz", **saved)
    f = d / "checks.json"
    registered(checks, f)
    receipt([d / "data.npz", f], mark)
    return mark


def train(root, reg):
    p105 = read(Path(reg["p105"]) / "models.json")
    out = {}
    for s, origins in reg["graphs"].items():
        for o in origins:
            blocks = []
            for t in [t for t in reg["tasks"] if t["seed"] == s]:
                with (
                    np.load(path(root, t, o) / "data.npz") as z,
                    np.load(Path(reg["parent"]) / "cases" / s / o / t["slot"] / "labels.npz") as v,
                ):
                    for r in ("paired", "clean"):
                        inv = v[r + "_inverse"]
                        sp = z[r + "_sparse"]
                        if len(inv):
                            blocks.append(
                                (
                                    t,
                                    r,
                                    inv,
                                    np.concatenate(
                                        [v[r + "_features"], z[r + "_extra"][sp]], axis=2
                                    ),
                                    gains(v, r),
                                )
                            )
            for fold in range(4):
                key = f"{s}/{o}/{fold}"
                old = p105[key]
                train_blocks = [b for b in blocks if reg["folds"][b[0]["work"]] != fold]
                x, y, w = weighted_arrays(train_blocks)
                assert {b[0]["work"] for b in train_blocks} == set(old["training_works"])
                flat = x.reshape(-1, 20)
                fw = np.repeat(w / 2, 2)
                center = fw @ flat
                scale = np.sqrt(fw @ ((flat - center) ** 2)).clip(1e-6)
                target = (y[:, 1] - y[:, 0]) / (2 * old["common"]["target_scale"])
                dx = (x[:, 1] - x[:, 0]) / (2 * scale)
                slopes = {}
                for name, cols in COLUMNS.items():
                    coef = ridge(dx[:, cols], target, w)
                    slope = np.zeros(20)
                    slope[list(cols)] = np.asarray(coef) / (2 * scale[list(cols)])
                    slopes[name] = slope.tolist()
                    if name == "old":
                        np.testing.assert_allclose(
                            coef, old["heads"]["chosen"]["rank"], rtol=1e-9, atol=1e-12
                        )
                out[key] = dict(
                    slopes=slopes,
                    training_pairs=len(w),
                    scale=scale.tolist(),
                    training_works=old["training_works"],
                )
    f = root / "ranks.json"
    registered(out, f)
    receipt(
        [f, root / "bank-complete.json", root / "registration.json"], root / "fit-complete.json"
    )


def score_role(reg, t, o, role, clips, z, src, g, models, ranks, cuts, cal):
    rows, stats = [], {}
    s = t["seed"]
    pcm = clips[role]
    write_sxa(src, pcm, t["rate"])
    base = z[role + "_base"]
    g.write_bytes(player(base))
    ids = z[role + "_ids"]
    sp = z[role + "_sparse"]
    x = z[role + "_x"].astype(float)
    rev = z[role + "_reverse"]
    extra = z[role + "_extra"]
    h, c, a, b = ids.T
    pp = (
        (linear(base[h[:, None], c[:, None], 0, np.stack([a, b], 1)]) - linear(rev)) ** 2
        * np.where(np.stack([a, b], 1) == 128, 1, 2)
        / (256 * 96)
    )
    cache = {}

    def render(mask, margin, slope, stages):
        ix = np.flatnonzero(mask)
        # Different coefficient vectors can yield exactly the same static decision.
        token = (
            (ix.tobytes(), margin[ix].tobytes(), tuple(slope))
            if len(ix) and np.any(slope)
            else (ix.tobytes(), (margin[ix] > 0).tobytes())
        )
        if token in cache:
            return cache[token]
        g.write_bytes(player(base))
        wave, dyn, act = probe(reg, src, g, ids[ix], rev[ix], margin[ix], slope, True)
        np.testing.assert_array_equal(
            act, 1 + ((margin[ix] + (dyn[:, 1] - dyn[:, 0]) @ slope) > 0).astype(int)
        )
        decisions = np.zeros(len(ids), int)
        decisions[ix] = act
        tape = base.copy()
        which = act - 1
        tape[h[ix], c[ix], 0, np.where(which, b[ix], a[ix])] = rev[ix, which]
        g.write_bytes(player(tape))
        frozen, _ = replay(reg["binary"], str(g), src, POLICY, None)
        np.testing.assert_array_equal(wave, frozen)
        native = native_scores(wave, clips["clean"], t["rate"])
        item = dict(native=native)
        if stages:
            _, tr = replay(reg["binary"], str(g), src, "current", "stages")
            item.update(
                raw=native_scores(raw_wave(tr), clips["clean"], t["rate"]),
                direct=dict(editable_hf_rms=direct_rms(tape, z["original"], z[role + "_patch"])),
            )
        audit = dict(
            active=len(ix),
            power=float(pp[ix, which].sum()),
            sampled=decisions[sp].tolist(),
            side_switches=int(
                np.sum((margin[ix] + (extra[ix, 1] - extra[ix, 0]) @ slope > 0) != (act == 2))
            ),
            changed_prior=int(np.sum(np.any(dyn != extra[ix], axis=(1, 2)))),
        )
        cache[token] = item, audit
        return item, audit

    for fold in range(4) if cal else [reg["folds"][t["work"]]]:
        key = f"{s}/{o}/{fold}"
        m = models[key]
        rank = ranks[key]
        assert t["work"] not in rank["training_works"]
        activity, _ = predict(x, m["common"], m["heads"]["chosen"], "chosen")
        arms = ["old", "both"] if cal else [*COLUMNS, "off", *(f"random{j}" for j in range(8))]
        random_scores = {}
        if not cal:
            for i in range(4):
                rng = np.random.default_rng(int(digest([106, s, o, t["slot"], role, i])[:12], 16))
                v = rng.choice([-1.0, 1.0], size=len(ids))
                random_scores[f"random{2 * i}"] = v
                random_scores[f"random{2 * i + 1}"] = -v
        for arm in arms:
            co = np.asarray(rank["slopes"].get(arm, np.zeros(20)))
            static = (
                random_scores[arm] if arm.startswith("random") else (x[:, 1] - x[:, 0]) @ co[:17]
            )
            settings = (
                ["zero", "upper", "off"]
                if cal
                else (["zero", "selected"] if arm in ("old", "both") else ["zero"])
            )
            for name in settings:
                opt = cuts[key][arm]["selected"] if name == "selected" else name
                threshold = {"zero": 0.0, "upper": m["upper"]["chosen"], "off": np.inf}[opt]
                mask = (activity > threshold) & (arm != "off")
                for scope in ["all"] if cal else ["all", "sample"]:
                    active = mask.copy()
                    if scope == "sample":
                        active[:] = False
                        active[sp] = mask[sp]
                    item, audit = render(active, static, co[17:], not cal)
                    label = f"{arm}/{name}"
                    stats[f"{fold}/{role}/{scope}/{label}"] = audit
                    for stage, vals in item.items():
                        scores = {k: vals[k] for k in set(PRIMARY + CLEAN)} if cal else vals
                        rows.append(
                            dict(
                                source=t["source"],
                                case=t["slot"],
                                role=role,
                                scope=scope,
                                path=label,
                                stage=stage,
                                fold=fold,
                                scores=scores,
                            )
                        )
    return rows, stats


def score_case(args):
    root, reg, t, o, cal = args
    s = t["seed"]
    d = root / ("calibration" if cal else "review") / s / o / t["slot"]
    d.mkdir(exist_ok=True, parents=True)
    mark = d / "complete.json"
    if mark.exists():
        checked_receipt(mark)
        return mark
    models = read(Path(reg["p105"]) / "models.json")
    ranks = read(root / "ranks.json")
    cuts = {} if cal else read(root / "choices.json")
    clips = read_pair(t)
    rows = []
    stats = {}
    torch.set_num_threads(1)
    with np.load(path(root, t, o) / "data.npz") as z, tempfile.TemporaryDirectory() as tmp:
        src, g = Path(tmp) / "in.sxa", Path(tmp) / "tape.onnx"
        for role in clips:
            role_rows, role_stats = score_role(
                reg, t, o, role, clips, z, src, g, models, ranks, cuts, cal
            )
            rows.extend(role_rows)
            stats.update(role_stats)
    f = d / "scores.json"
    registered(dict(rows=rows, stats=stats), f)
    receipt([f], mark)
    return mark


def finalize(root, marks, cal):
    groups = defaultdict(list)
    for f in marks:
        groups[f.parent.parent.parent.name + "/" + f.parent.parent.name].extend(
            read(f.parent / "scores.json")["rows"]
        )
    if cal:
        result = {
            f"{key}/{fold}": {
                arm: choose([r for r in rr if r["fold"] == fold], arm) for arm in ("old", "both")
            }
            for key, rr in groups.items()
            for fold in range(4)
        }
        f = root / "choices.json"
        registered(result, f)
        receipt([f, root / "fit-complete.json", *marks], root / "frozen.json")
        return
    results = []
    for key, rows in groups.items():
        comparisons = {}
        verdict = {}
        for scope in ("all", "sample"):
            for role in ("clean", "paired"):
                for stage in ("direct", "raw", "native"):
                    block = [
                        r
                        for r in rows
                        if (r["scope"], r["role"], r["stage"]) == (scope, role, stage)
                    ]
                    draws = defaultdict(list)
                    for r in block:
                        if r["path"].startswith("random"):
                            draws[r["source"], r["case"]].append(r["scores"])
                    for (src, slot), vs in draws.items():
                        assert len(vs) == 8
                        mean = {
                            k: None
                            if any(v[k] is None for v in vs)
                            else float(np.mean([v[k] for v in vs]))
                            for k in vs[0]
                        }
                        block.append(dict(source=src, case=slot, path="random/zero", scores=mean))
                    for a, b in [
                        ("both/zero", "old/zero"),
                        ("both/zero", "random/zero"),
                        ("both/zero", "off/zero"),
                        ("old/zero", "random/zero"),
                        ("weight/zero", "old/zero"),
                        ("overlap/zero", "old/zero"),
                        ("both/zero", "overlap/zero"),
                        ("both/zero", "weight/zero"),
                        ("both/selected", "old/selected"),
                        ("both/selected", "off/zero"),
                    ]:
                        label = f"{scope}/{role}/{stage}/{a}-{b}"
                        comparisons[label] = strict_paired_recordings(block, a, b)
        for point, ctls in [
            ("zero", ["old/zero", "random/zero", "off/zero"]),
            ("selected", ["old/selected", "off/zero"]),
        ]:
            ok = True
            for ctl in ctls:
                for role, metrics in [("paired", PRIMARY), ("clean", CLEAN)]:
                    vals = comparisons[f"all/{role}/native/both/{point}-{ctl}"]
                    for k in metrics:
                        met = vals[k]
                        ok &= not met["undefined_sources"] and met["mean_delta"] <= 0
                        if role == "paired" and k == PRIMARY[0]:
                            ok &= met["paired_source_bootstrap_95"][1] < 0
            verdict[point] = bool(ok)
        f = root / "assessment" / (key.replace("/", "-") + ".json")
        f.parent.mkdir(exist_ok=True)
        registered(dict(comparisons=comparisons, verdict=verdict), f)
        results.append(f)
    receipt([*results, *marks, root / "frozen.json"], root / "complete.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "bank", "fit", "calibrate", "review"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--parent", type=Path)
    ap.add_argument("--binary", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    root = args.root.resolve()
    if args.mode == "prepare":
        return prepare(root, args.parent.resolve(), args.binary.resolve())
    assert Path(__file__).resolve().parents[1] == root / "source/training"
    reg = read(root / "registration.json")
    verify(reg["hashes"])
    if args.mode == "fit":
        checked_receipt(root / "bank-complete.json")
        return train(root, reg)
    if args.mode == "bank":
        tasks = [
            (root, reg, t, o) for t in reg["tasks"] + reg["cal"] for o in reg["graphs"][t["seed"]]
        ]
        with ProcessPoolExecutor(args.workers) as pool:
            marks = list(pool.map(extract, tasks))
        assert len(set(marks)) == 400
        receipt(marks, root / "bank-complete.json")
        return
    cal = args.mode == "calibrate"
    checked_receipt(root / ("fit-complete.json" if cal else "frozen.json"))
    tasks = [
        (root, reg, t, o, cal)
        for t in reg["cal" if cal else "tasks"]
        for o in reg["graphs"][t["seed"]]
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        marks = list(pool.map(score_case, tasks))
    assert len(set(marks)) == len(tasks)
    finalize(root, marks, cal)


if __name__ == "__main__":
    main()
