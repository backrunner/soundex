"""Actual raw and localized Rust output of frozen P102 heads and scope-matched oracle recovery."""

import argparse
import itertools
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from evaluation.rendered_patch import (
    CLEAN,
    HOPS,
    PRIMARY,
    direct_rms,
    linear,
    native_arrays,
    player,
)
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.rust_bridge import read_sxa, write_sxa
from models.bin_action import ARMS, BinActionHead
from scripts.audit_crossover_attribution import replay
from scripts.audit_rendered_patch import raw_wave
from scripts.review_hf_level_change import START, scores
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import POLICY
from scripts.run_longform_review import checked_receipt, receipt


def register(root):
    dest = root / "procedures" / Path(__file__).name
    if not dest.exists():
        shutil.copyfile(__file__, dest)
    if dest.read_bytes() != Path(__file__).read_bytes():
        raise ValueError("scoring procedure changed")
    receipt(
        [dest, root / "registration.json", root / "train-procedure.json"],
        root / "review-procedure.json",
    )


def arrays_for_head(obs, follow, trace):
    n, ch = obs.shape[:2]
    prev = np.concatenate((obs[:1, :, 0], obs[:-1, :, 0]))
    valid = np.ones((n, ch, 1), np.float32)
    valid[0] = 0
    memory = np.concatenate((prev, valid), -1).reshape(n * ch, 130)
    cond = np.asarray([h["condition"] for h in trace["traces"]], np.float32)
    return [
        torch.from_numpy(v)
        for v in (
            obs.reshape(n * ch, 2, 1, 129),
            cond.reshape(n * ch, 1, 3),
            follow.reshape(n * ch, 2, 1, 129),
            memory,
        )
    ]


@torch.no_grad()
def review_case(args):
    root, reg, t = args
    torch.set_num_threads(1)
    s, o = t["seed"], t["origin"]
    rel = Path(s) / o / t["cohort"] / t["case"]
    dest = root / "cases" / rel
    dest.mkdir(exist_ok=True, parents=True)
    marker = dest / "complete.json"
    if marker.exists():
        checked_receipt(marker)
        return marker
    old = Path(reg["prior"])
    bdir = old / "cases" / rel
    rdir = old / "resolution/cases" / rel
    checked_receipt(bdir / "complete.json")
    checked_receipt(rdir / "complete.json")
    baseline = read(bdir / "results.json")
    oracle = read(rdir / "scores.json")
    if t != baseline["task"] or t != oracle["task"]:
        raise ValueError("unaligned comparator case")
    rows = [v for v in baseline["detail"] if v["path"] in ("follow", "untreated", "identity")]
    rows.extend(v for v in oracle["rows"] if v["path"] in ("fine", "fine_fo"))
    inp, rate = read_sxa(t["input"])
    ref, sr = read_sxa(t["ref"])
    if sr != rate or ref.shape != inp.shape:
        raise ValueError("unaligned physical timeline")
    target = ref[START - 128 : (HOPS - 2) * 128]
    end = slice(START, (HOPS - 1) * 128)
    stats = {}
    with tempfile.TemporaryDirectory() as dd:
        d = Path(dd)
        binary = reg["binary"]
        for role, pcm in (("clean", ref), ("paired", inp)):
            src = d / (role + ".sxa")
            write_sxa(src, pcm[: HOPS * 128], rate)
            _, base = replay(binary, t["graph"], src, "current", "stages")
            obs, follow, patch = native_arrays(base)
            if role == "clean":
                original = obs.copy()
            tensors = arrays_for_head(obs, follow, base)
            valid = patch >= 0
            rows.append(
                dict(
                    role=role,
                    stage="direct",
                    path="follow",
                    scores={"hf_magnitude_error_rms": direct_rms(follow, original, patch)},
                )
            )
            for k in ("fine", "fine_fo"):
                rows.append(
                    dict(
                        role=role,
                        stage="direct",
                        path=k,
                        scores={"hf_magnitude_error_rms": oracle["direct"][role][k]},
                    )
                )
            measurements = {}
            actions = {}
            for arm in (*ARMS, "p100_current"):
                graph = (
                    Path(reg["p100"]) / "graphs" / s / "current" / o / "diagnostic.onnx"
                    if arm == "p100_current"
                    else root / "graphs" / s / arm / o / "diagnostic.onnx"
                )
                wave, _ = replay(binary, str(graph), src, POLICY, None)
                _, stages = replay(binary, str(graph), src, "current", "stages")
                actual = np.array([h["prediction"] for h in stages["traces"]], np.float32).reshape(
                    follow.shape
                )
                np.testing.assert_array_equal(actual[:, :, 1], follow[:, :, 1])
                for stage, w in (("native", wave), ("raw", raw_wave(stages))):
                    rows.append(
                        dict(
                            role=role, stage=stage, path=arm, scores=scores(w[end], target, rate)[0]
                        )
                    )
                rows.append(
                    dict(
                        role=role,
                        stage="direct",
                        path=arm,
                        scores={"hf_magnitude_error_rms": direct_rms(actual, original, patch)},
                    )
                )
                if arm == "p100_current":
                    continue
                p = root / "fits" / s / o / (("two" if arm == "two" else "three") + ".pth")
                model = BinActionHead(arm).eval()
                model.load_state_dict(torch.load(p, weights_only=True, map_location="cpu"))
                ref_t, _ = model(*tensors)
                want = ref_t.numpy().reshape(actual.shape)
                idx = model.select(*tensors).numpy().reshape(valid.shape)
                same = idx == 0
                observe = (idx == 1) | ((idx == 2) & (arm == "same_mask"))
                # Native warmup replaces the model output by the observed spectrum.
                want[:80] = obs[:80]
                idx[:80] = 0
                discrepancy = abs(actual[:, :, 0] - want[:, :, 0])
                outside = ~np.isclose(actual[:, :, 0], want[:, :, 0], atol=5e-5, rtol=1e-6)
                # Preserve all mismatches for the independent correspondence decision.
                parity = dict(
                    bins=discrepancy.size,
                    max_db=float(discrepancy.max()),
                    misses=[
                        (p.tolist(), float(discrepancy[tuple(p)])) for p in np.argwhere(outside)
                    ],
                    follow_mismatch=int(
                        np.count_nonzero((actual[:, :, 0] != follow[:, :, 0]) & same)
                    ),
                    observe_mismatch=int(
                        np.count_nonzero((actual[:, :, 0] != obs[:, :, 0]) & observe)
                    ),
                )
                actions[arm] = idx
                delta = (linear(actual[:, :, 0]) - linear(original[:, :, 0])) ** 2
                scale = np.full(129, 2 / (256 * 96))
                scale[[0, -1]] = 1 / (256 * 96)
                measurements[arm] = (delta * scale)[valid]
                stats[role + "/" + arm] = dict(
                    parity=parity,
                    actions=[int((idx[valid] == a).sum()) for a in range(3)],
                    movable_actions=[
                        int(((idx == a) & valid & (follow[:, :, 0] != obs[:, :, 0])).sum())
                        for a in range(3)
                    ],
                )
                if arm in ("two", "three"):
                    # P101 held the proposal fixed outside the 166-hop intervention. Match the
                    # oracle's exact action window as well as reporting normal continuous output.
                    tape = follow.copy()
                    np.copyto(tape[:, :, 0], actual[:, :, 0], where=valid)
                    graph_replay = d / "timelocked.onnx"
                    graph_replay.write_bytes(player(tape))
                    wave, _ = replay(binary, str(graph_replay), src, POLICY, None)
                    rows.append(
                        dict(
                            role=role,
                            stage="matched_window",
                            path=arm,
                            scores=scores(wave[end], target, rate)[0],
                        )
                    )
            if not np.array_equal(actions["three"], actions["same_mask"]):
                raise ValueError("changed same-mask decisions")
            for control in ("two", "same_mask"):
                gain = measurements[control] - measurements["three"]
                stats[role + "/three-vs-" + control] = dict(
                    gross=float(gain.clip(min=0).sum()),
                    cost=float((-gain).clip(min=0).sum()),
                    net=float(gain.sum()),
                )
    f = dest / "scores.json"
    registered(dict(task=t, rows=rows, stats=stats), f)
    receipt([f], marker)
    return marker


def ratio(rows):
    """Paired recording-level difference ratio with undefined resamples disclosed."""
    metric = PRIMARY[0]
    by = {}
    for r in rows:
        arms = {
            "two/paired/matched_window",
            "three/paired/matched_window",
            "fine/paired/native",
            "fine_fo/paired/native",
        }
        if r["path"] in arms:
            by.setdefault(r["source"], {}).setdefault(r["case"], {})[r["path"]] = r["scores"][
                metric
            ]
    values = []
    for source in sorted(by):
        pairs = []
        for paths in by[source].values():
            pairs.append(
                [
                    paths["two/paired/matched_window"] - paths["three/paired/matched_window"],
                    paths["fine_fo/paired/native"] - paths["fine/paired/native"],
                ]
            )
        values.append(np.mean(pairs, axis=0))
    matrix = np.array(values)
    mean = matrix.mean(0)
    rng = np.random.default_rng(71)
    boot = matrix[rng.integers(len(matrix), size=(2000, len(matrix)))].mean(1)
    ok = boot[:, 1] > 0
    return dict(
        sources=len(values),
        model_gain=float(mean[0]),
        oracle_gain=float(mean[1]),
        fraction=float(mean[0] / mean[1]) if mean[1] > 0 else None,
        fraction_ci=np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975]).tolist()
        if ok.all()
        else None,
        nonpositive_resamples=int((~ok).sum()),
    )


def assess(root, reg, marks):
    if len(marks) != len(reg["evaluation"]) or len(set(marks)) != 154:
        raise ValueError("incomplete native evaluation")
    groups = {}
    parity = []
    for f in marks:
        d = read(f.parent / "scores.json")
        t = d["task"]
        group = groups.setdefault((t["seed"], t["origin"], t["cohort"]), [])
        group.extend(
            dict(
                source=t["source"],
                case=t["case"],
                codec=t["codec"],
                path="/".join((v["path"], v["role"], v["stage"])),
                scores=v["scores"],
            )
            for v in d["rows"]
        )
        parity.extend(v["parity"] for v in d["stats"].values() if "parity" in v)
    files = []
    cells = []
    for (s, o, c), rows in groups.items():
        comp = {}
        for role, stage in itertools.product(
            ("paired", "clean"), ("native", "raw", "direct", "matched_window")
        ):
            suffix = "/" + role + "/" + stage
            controls = list(
                ("two",)
                if stage == "matched_window"
                else ("two", "same_mask", "follow", "repeated", "p100_current", "fine", "fine_fo")
            )
            if stage in ("native", "raw"):
                controls.append("identity")
            if stage == "native":
                controls.append("untreated")
            for a, b in [
                *(("three", b) for b in controls),
                *([("two", "follow")] if stage != "matched_window" else []),
            ]:
                comp[a + "-vs-" + b + suffix] = strict_paired_recordings(
                    rows, a + suffix, b + suffix
                )
        by_codec = {
            codec: strict_paired_recordings(
                [r for r in rows if r["codec"] == codec], "three/paired/native", "two/paired/native"
            )
            for codec in sorted({r["codec"] for r in rows})
        }

        def criterion(w, strict):
            return (
                not w["undefined_sources"]
                and w["sources"] > 0
                and (w["mean_delta"] < 0 if strict else w["mean_delta"] <= 0)
            )

        check = {"direct": {}, "paired": {}, "clean": {}}
        for b in ("two", "same_mask", "follow"):
            check["direct"][b] = criterion(
                comp["three-vs-" + b + "/paired/direct"][PRIMARY[0]], True
            )
            for i, k in enumerate(PRIMARY):
                check["paired"][b + "/" + k] = criterion(
                    comp["three-vs-" + b + "/paired/native"][k], i == 0
                )
        for b, k in itertools.product(("two", "follow"), CLEAN):
            check["clean"][b + "/" + k] = criterion(
                comp["three-vs-" + b + "/clean/native"][k], False
            )
        cell = dict(seed=s, origin=o, cohort=c, checks=check)
        f = root / "assessment" / s / o / (c + ".json")
        f.parent.mkdir(parents=True, exist_ok=True)
        registered(
            dict(
                **cell,
                comparisons=comp,
                by_codec=by_codec,
                recovery=ratio(rows) if c == "cross" else None,
            ),
            f,
        )
        files.append(f)
        cells.append(cell)
    passed = all(
        all(all(v.values()) for v in cell["checks"].values())
        for cell in cells
        if cell["cohort"] == "cross"
    )
    f = root / "decision.json"
    registered(
        dict(
            cells=cells,
            quality_passed=passed,
            parity=dict(
                bins=sum(v["bins"] for v in parity),
                max_db=max(v["max_db"] for v in parity),
                misses=sum(len(v["misses"]) for v in parity),
                follow_mismatch=sum(v["follow_mismatch"] for v in parity),
                observe_mismatch=sum(v["observe_mismatch"] for v in parity),
            ),
        ),
        f,
    )
    receipt(marks, root / "cases-complete.json")
    receipt(
        [
            *files,
            f,
            root / "cases-complete.json",
            root / "frozen.json",
            root / "review-procedure.json",
        ],
        root / "complete.json",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("register", "score"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    root = a.output.resolve()
    if a.mode == "register":
        return register(root)
    reg = read(root / "registration.json")
    verify(reg["hashes"])
    checked_receipt(root / "frozen.json")
    checked_receipt(root / "review-procedure.json")
    with ProcessPoolExecutor(a.workers) as pool:
        marks = []
        for f in pool.map(review_case, [(root, reg, t) for t in reg["evaluation"]]):
            marks.append(f)
            if len(marks) % 32 == 0:
                print("completed", len(marks), flush=True)
    assess(root, reg, marks)


if __name__ == "__main__":
    main()
