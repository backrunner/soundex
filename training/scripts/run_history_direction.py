"""P99 fixed-amplitude one-hop correction-direction study on the sealed P98 panels."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
import torch

from evaluation.head_export import NAMES, session_for
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from models.envelope_probe import probe_inputs
from models.history_direction import HistoryDirection, direction_db, direction_features, grid_amount
from models.shared_support_probe import DIM, eligibility, solve
from scripts.audit_crossover_attribution import METRICS
from scripts.audit_fused_spectrum import snapshot
from scripts.review_editable_change import eligible
from scripts.review_shared_support_probe import decreases, render
from scripts.review_window_factorial import COHORTS
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import CLEAN_METRICS, POLICY, feature_pair
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import batch_pool, clips_for
from scripts.run_shared_support_probe import REGION, load_parent
from scripts.run_signed_correction import inventory

ARMS = ("current", "history", "repeated")
DIRECT = ("paired_rms", "clean_rms", "paired_power", "clean_power")
SIGN_GROUPS = ("reverse", "beyond", "inside", "zero_parent")


def prepare(root, p98):
    old = read(p98 / "registration.json")
    p97 = Path(old["prior"])
    p96 = Path(old["p96"])
    c = read(p96 / "registration.json")
    checked_receipt(p98 / "evidence-complete.json")
    verify(read(p97 / "registration.json")["hashes"])
    if not inventory(c):
        raise ValueError("reserved source inventory changed")
    root.mkdir(parents=True, exist_ok=False)
    snapshot(root)
    files = [
        p98 / "evidence-complete.json",
        p98 / "budget/frozen.json",
        p97 / "registration.json",
        p96 / "registration.json",
    ]
    for s in c["schedules"]:
        files.append(p98 / "budget" / f"fit-{s}.json")
        for t in ("fit", "transfer"):
            files.extend((p97 / f"{t}-grid-{s}.json", p98 / "budget" / f"{t}-cases-{s}.json"))
    files.extend(p for p in (root / "source").rglob("*") if p.is_file())
    registered(
        dict(
            p96=str(p96),
            p97=str(p97),
            p98=str(p98),
            hashes={str(p): sha256_file(p) for p in files},
            hypothesis="At fixed symmetric physical magnitude, the preceding observed hop helps identify whether to reverse the P96 residual. Score all four inherited schedule/origin cells. Reused TRAIN music and stereo AAC rechecks only.",
            amplitude="Use absolute P98 budget_fit proposal clipped to symmetric available physical amplitude room on every bin. Sign arms have identical direct treatment power on both roles at every bin, bounded by the pre-existing P98 clean fit allocation. Fallback axis on parent ties is increasing amplitude.",
            fit="Fit current x (eight coordinates) or x plus the four spectral-coordinate differences against the immediately previous physical-channel hop. Pooled paired least-squares to the relative +-1 target, weighted by common amount times abs(original minus observed), standardized slope ridge 1e-6, zero-margin tie follows parent. Clean reference has zero sign-dependent cost. Repeated uses exactly the fitted history coefficients with all four differences zero, and common frozen generator real state. All arms get exactly the same amplitude.",
            gates="Transfer in all four cells: lower paired grid RMS vs current, repeated and P97 spectral, no higher clean RMS vs all three. On pooled recording-mean target energy, more correctly signed reversal energy and no less correctly signed beyond-parent energy vs current and repeated. Native compressed magnitude strictly lower, shape-change and attack no higher vs current, repeated and P97 spectral. Native clean HF magnitude and full PCM no higher vs frozen P96 same policy. Decisions use means. All source deltas retained, seed 71 and 2000 paired recording bootstrap draws. Oracle with perfect sign is diagnostic only.",
            exposure="All 640 paired/clean slots per fit schedule, 328 isolated music slots in opposite transfer schedule, all prior native role cases and exposed AAC works. Score hops 89 through penultimate. No generator updates, extra lookahead or additional source exposure.",
        ),
        root / "registration.json",
    )


@torch.no_grad()
def history_bank(root, reg, c, seed, feature_builder=direction_features):
    p96, p97 = Path(reg["p96"]), Path(reg["p97"])
    bank = c["schedules"][seed]
    clips = clips_for(root, c, seed, "history")
    output = root / "history" / seed
    output.mkdir(parents=True, exist_ok=True)
    checked_receipt(p97 / f"fit-grid-{seed}.json")
    files = []
    for offset in range(0, len(bank), 4):
        items = batch_pool(bank[offset : offset + 4], clips)
        roles = feature_pair(p96, Path(c["prior"]), c, seed, offset, items)
        for i, ((obj, ctx), features) in enumerate(zip(items, roles, strict=True), offset):
            b = obj.batch
            identity = b["identity"].bool()
            designs, masks = [], []
            for role, x in zip((~identity, identity), features, strict=True):
                v = {k: b[k][role] for k in ("rate", "active", "cutoff")}
                _, _, cond = probe_inputs(dict(v, x=x), ctx[role])
                cur = x[:, 0, REGION]
                prev = x[:, 0, REGION.start - 1 : -2]
                designs.append(feature_builder(cur, prev, cond[:, REGION]))
                masks.append(eligibility(cond[:, REGION]))
            for j, mask in enumerate(masks[0] & masks[1]):
                key = f"{i:03d}-{j}"
                z = np.stack([v[j][mask].numpy() for v in designs])
                with np.load(p97 / "fit-grid" / seed / (key + ".npz")) as locked:
                    np.testing.assert_array_equal(z[..., :DIM], locked["x"])
                dest = output / (key + ".npy")
                with dest.open("xb") as f:
                    np.save(f, z[..., DIM:])
                files.append(dest)
    if len(files) != 640:
        raise ValueError("incomplete history grid")
    receipt(files, root / f"history-{seed}.json")


def fit_directions(root, reg, c, seed):
    p97, p98 = Path(reg["p97"]), Path(reg["p98"])
    budget = read(p98 / "budget" / f"fit-{seed}.json")
    result = {}
    for o in c["origins"]:
        amount_co = np.array(budget[o]["coefs"]["budget_fit"], np.float32)
        moments = np.zeros((12, 12))
        target = np.zeros(12)
        clean_power = 0.0
        for name in sorted(read(p97 / f"fit-grid-{seed}.json")["files"]):
            path = Path(name)
            with np.load(path) as z:
                hist = np.load(root / "history" / seed / (path.stem + ".npy"))
                d = z[o]
                mag = grid_amount(z["x"], d, amount_co)
                x = np.concatenate([z["x"][0], hist[0]], -1).astype(np.float64)
                y = z["target"]
                weights = mag[0] * abs(y)
                label = np.sign(y) * np.where(d[0] < 0, -1, 1)
                moments += x.T @ (weights[:, None] * x)
                target += x.T @ (weights * label)
                clean_power += np.sum(mag[1] ** 2)
        current = np.pad(solve(moments, target, DIM), (0, 4))
        history = solve(moments, target, 12)
        cap = budget[o]["actual_fit_power"]
        if clean_power > cap * (1 + 1e-6):
            raise ValueError("common symmetric amount exceeds preceding attained clean budget")
        result[o] = dict(
            current=current.tolist(),
            history=history.tolist(),
            repeated=history.tolist(),
            budget=amount_co.tolist(),
            moments=moments.tolist(),
            rhs=target.tolist(),
            clean_power=clean_power,
            p98_clean_power=cap,
        )
    registered(result, root / f"fit-{seed}.json")


def export(root, reg, c, seed, o, arm, row):
    p96 = Path(reg["p96"])
    parent = load_parent(p96, c, seed, o)
    wrapper = HistoryDirection(
        parent, row["budget"], row[arm], real_history=arm == "history"
    ).eval()
    directory = root / "graphs" / seed / arm / o
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "diagnostic.onnx"
    dim = parent.state_size
    original = p96 / "training" / seed / "hf_control" / o / "diagnostic.onnx"
    args = (
        torch.full((2, 2, 1, 129), -40.0),
        torch.ones(2, 1, 1538),
        torch.ones(2, 1, 3),
        torch.zeros(2, dim + 130),
    )
    torch.onnx.export(
        wrapper,
        args,
        str(path),
        input_names=list(NAMES[:4]),
        output_names=list(NAMES[4:]),
        dynamic_axes={k: {0: "channels"} for k in NAMES},
        opset_version=17,
        dynamo=False,
    )
    graph = onnx.load(path)
    props = {v.key: v.value for v in onnx.load(original).metadata_props}
    onnx.helper.set_model_props(
        graph,
        {
            **props,
            "soundex.study": "p99-history-direction",
            "soundex.direction_history": "one observed hop; 129 dB bins and validity per channel",
        },
    )
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, path)
    session, parent_session = session_for(path), session_for(original)
    rng = np.random.default_rng(99)
    peak = 0.0
    for ch, rate in itertools.product((1, 2), (44100, 48000)):
        state = np.zeros((ch, dim + 130), np.float32)
        for hop in range(8):
            if hop == 5:
                state.fill(0)
            features = rng.uniform(-110, -5, (ch, 2, 1, 129)).astype("f")
            features[:, 1] = rng.uniform(-np.pi, np.pi, features[:, 1].shape)
            if hop == 2:
                features[0, 0] = -200
            cond = np.tile(np.float32([rate / 48000, 0.75, hop not in (0, 3)]), (ch, 1, 1))
            feed = dict(
                features=features,
                context=rng.random((ch, 1, 1538), dtype=np.float32),
                condition=cond,
                state=state,
            )
            out, next_state = session.run(None, feed)
            pred, next_parent = parent_session.run(None, {**feed, "state": state[:, :dim].copy()})
            cur = features[:, 0]
            prev = (
                np.where(state[:, -1:, None] > 0, state[:, None, dim:-1], cur)
                if arm == "history"
                else cur
            )
            wanted = direction_db(
                *(torch.from_numpy(v) for v in (cur, prev, pred[:, 0], cond)),
                wrapper.budget,
                wrapper.coef,
            ).numpy()
            np.testing.assert_allclose(out[:, 0], wanted, atol=5e-5, rtol=1e-6)
            np.testing.assert_array_equal(out[:, 1], pred[:, 1])
            np.testing.assert_array_equal(next_state[:, :dim], next_parent)
            np.testing.assert_array_equal(next_state[:, dim:-1], cur[:, 0])
            np.testing.assert_array_equal(next_state[:, -1], 1)
            peak = max(peak, float(abs(out[:, 0] - wanted).max()))
            state = next_state
    registered(
        dict(max_db=peak, synthetic_hops=32, base_state_phase_exact=True), directory / "export.json"
    )
    receipt([path, directory / "export.json"], directory / "complete.json")


def direct(root, reg, old, c, seed, tag):
    p97 = Path(reg["p97"])
    src = seed if tag == "fit" else next(s for s in c["schedules"] if s != seed)
    checked_receipt(p97 / f"{tag}-grid-{seed}.json")
    checked_receipt(root / f"history-{src}.json")
    old_fit = read(p97 / f"fit-{seed}.json")
    fitted = read(root / f"fit-{seed}.json")
    rows = []
    for name in sorted(read(p97 / f"{tag}-grid-{seed}.json")["files"]):
        slot = Path(name).stem
        with np.load(name) as z, np.load(p97 / "fit-grid" / src / (slot + ".npz")) as same:
            x = z["x"]
            np.testing.assert_array_equal(x, same["x"])
            h = np.load(root / "history" / src / (slot + ".npy"))
            y = z["target"]
            frames = int(z["frames"])
            for o, v in fitted.items():
                d = z[o]
                budget = np.array(v["budget"], np.float32)
                mag = grid_amount(x, d, budget)
                axis = np.where(d < 0, -1, 1)
                scores = {a: x @ np.asarray(v[a][:DIM], np.float32) for a in ARMS}
                scores["history"] += h @ np.asarray(v["history"][DIM:], np.float32)
                changes = {a: np.where(scores[a] < 0, -axis, axis) * mag for a in ARMS}
                changes["oracle"] = np.stack((np.where(y < 0, -mag[0], mag[0]), mag[1]))
                changes["parent_direction"] = axis * mag
                changes["spectral"] = (
                    np.clip(x @ np.array(old_fit[o]["coefs"]["spectral"], np.float32), 0, 1) * d
                )
                reverse = y * d[0] < 0
                beyond = (y * d[0] > 0) & (abs(y) > abs(d[0]))
                zero = d[0] == 0
                groups = (reverse, beyond, ~(reverse | beyond | zero), zero)
                for arm, change in changes.items():
                    error = change.copy()
                    error[0] -= y
                    power = (error**2).sum(1) / frames
                    vals = dict(zip(DIRECT, [*np.sqrt(power), *power], strict=True))
                    vals["paired_applied_power"] = float(np.sum(change[0] ** 2) / frames)
                    for label, mask in zip(SIGN_GROUPS, groups, strict=True):
                        energy = y[mask] ** 2 / frames
                        correct = (change[0, mask] * y[mask]) > 0
                        vals[label + "_target"] = float(energy.sum())
                        vals[label + "_correct"] = float(energy[correct].sum())
                        vals[label + "_error"] = float(np.sum(error[0, mask] ** 2) / frames)
                    rows.append(
                        dict(
                            case=slot,
                            source=old["slots"][src][slot]["source"],
                            path=f"{o}/{arm}",
                            scores=vals,
                        )
                    )
    comparisons = (*[a for a in ARMS if a != "history"], "spectral", "parent_direction", "oracle")
    agg = {
        o: {a: strict_paired_recordings(rows, f"{o}/history", f"{o}/{a}") for a in comparisons}
        for o in c["origins"]
    }
    for tab in agg.values():
        for a in ("current", "repeated", "oracle", "parent_direction"):
            for k in ("paired_applied_power", "clean_power"):
                assert all(d == 0 for d in tab[a][k]["source_deltas"].values())
        assert tab["oracle"]["paired_power"]["mean_delta"] >= 0
    f = root / f"{tag}-cases-{seed}.json"
    report = root / f"{tag}-direct-{seed}.json"
    registered(rows, f)
    registered(agg, report)
    receipt([f, report], root / f"{tag}-direct-{seed}-complete.json")


def review(root, reg, c, workers):
    p96, p97, p98 = (Path(reg[k]) for k in ("p96", "p97", "p98"))
    graphs = {
        f"{s}/{a}/{o}": str(root / "graphs" / s / a / o / "diagnostic.onnx")
        for s, a, o in itertools.product(c["schedules"], ARMS, c["origins"])
    }
    tasks = []
    cases = {}
    for role, group in (("paired", c["probes"]), ("clean", c["probes"]), ("aac", c["aac"])):
        for case in group:
            cases[case["id"] + "-" + role] = case
            tasks.append((root, p96, Path(c["p94"]), c["binary"], graphs, case, role))
    with ProcessPoolExecutor(workers) as pool:
        markers = list(pool.map(render, tasks))
    rows = []
    for m in markers:
        rows += read(m.parent / "scores.json")
        for old, arm in ((p97, "spectral"), (p98 / "budget", "budget_fit")):
            d = old / "native" / m.parent.name
            checked_receipt(d / "complete.json")
            rows.extend(r for r in read(d / "scores.json") if "/" + arm + "/" in r["path"])
    checked = []
    files = []
    for s, o in itertools.product(c["schedules"], c["origins"]):
        grid = read(root / f"transfer-direct-{s}.json")[o]
        tests = {
            f"{a}/{k}": decreases(grid[a][k], k == "paired_rms")
            for a, k in itertools.product(
                ("current", "repeated", "spectral"), ("paired_rms", "clean_rms")
            )
        }
        checked.append(dict(seed=s, origin=o, role="direct", tests=tests))
        signs = {}
        for a, k in itertools.product(("current", "repeated"), ("reverse", "beyond")):
            row = grid[a][k + "_correct"]
            signs[f"{a}/{k}"] = bool(
                grid[a][k + "_target"]["candidate_mean"] > 0
                and not row["undefined_sources"]
                and (row["mean_delta"] > 0 if k == "reverse" else row["mean_delta"] >= 0)
            )
        checked.append(dict(seed=s, origin=o, role="sign", tests=signs))
        for co, role in COHORTS:
            subset = [r for r in rows if eligible(r, cases, s, co, role)]
            cell = {}
            for stage in (POLICY,) if role == "aac" else (POLICY, "raw"):
                cmp = {
                    a: f"{s}/{a}/{o}/{stage}"
                    for a in (
                        "current",
                        "repeated",
                        "spectral",
                        "budget_fit",
                        "hf_control",
                        "hf_clean",
                    )
                }
                if stage == POLICY:
                    cmp.update(identity="identity/" + POLICY, untreated="untreated")
                cell[stage] = {
                    a: strict_paired_recordings(subset, f"{s}/history/{o}/{stage}", label)
                    for a, label in cmp.items()
                }
            f = root / "assessment" / s / o / co / (role + ".json")
            f.parent.mkdir(parents=True, exist_ok=True)
            registered(cell, f)
            files.append(f)
            if co == "cross":
                aa, mm = (
                    (("current", "repeated", "spectral"), METRICS)
                    if role == "paired"
                    else (("hf_control",), CLEAN_METRICS)
                )
                tests = {
                    f"{a}/{k}": decreases(cell[POLICY][a][k], role == "paired" and k == mm[0])
                    for a, k in itertools.product(aa, mm)
                }
                checked.append(dict(seed=s, origin=o, role=role, tests=tests))
    if len(markers) != 176 or len(checked) != 16:
        raise ValueError("incomplete review")
    registered(
        dict(checks=checked, passed=all(all(v["tests"].values()) for v in checked)),
        root / "decision.json",
    )
    receipt(markers, root / "native-cases.json")
    files.extend(
        root / f"{t}-direct-{s}-complete.json"
        for s, t in itertools.product(c["schedules"], ("fit", "transfer"))
    )
    receipt(
        [*files, root / "decision.json", root / "native-cases.json", root / "frozen.json"],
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
        raise ValueError("source snapshot or reservation drift")
    torch.set_num_threads(1)
    if a.mode in ("bank", "fit", "direct") and not a.seed:
        p.error("schedule required")
    if a.mode == "bank":
        return history_bank(root, reg, c, a.seed)
    if a.mode == "fit":
        checked_receipt(root / f"history-{a.seed}.json")
        fit_directions(root, reg, c, a.seed)
        for o, row in read(root / f"fit-{a.seed}.json").items():
            for arm in ARMS:
                export(root, reg, c, a.seed, o, arm, row)
        return
    if a.mode == "freeze":
        files = [root / "registration.json"]
        for s in c["schedules"]:
            files.extend([root / f"history-{s}.json", root / f"fit-{s}.json"])
            for o, arm in itertools.product(c["origins"], ARMS):
                f = root / "graphs" / s / arm / o / "complete.json"
                checked_receipt(f)
                files.append(f)
        return receipt(files, root / "frozen.json")
    checked_receipt(root / "frozen.json")
    if a.mode == "direct":
        for tag in ("fit", "transfer"):
            direct(root, reg, read(Path(reg["p97"]) / "registration.json"), c, a.seed, tag)
    else:
        review(root, reg, c, a.workers)


if __name__ == "__main__":
    main()
