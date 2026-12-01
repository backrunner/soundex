"""P100 follow-up: keep the exact switch mask but emit observed magnitude there."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
import torch

from evaluation.head_export import session_for
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from scripts.review_editable_change import eligible
from scripts.review_shared_support_probe import render
from scripts.review_window_factorial import COHORTS
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import POLICY
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_reversal_benefit import grids

ARMS = ("current", "harmonic")


def patch_graph(src, dst):
    """Change only Where's taken magnitude operand, keeping its selector and fallback."""
    g = onnx.load(src)
    prod = {name: n for n in g.graph.node for name in n.output}
    out = prod["output"]
    assert out.op_type == "Concat"
    mag = prod[out.input[0]]
    assert mag.op_type == "Unsqueeze"
    switch = prod[mag.input[0]]
    assert switch.op_type == "Where" and prod[switch.input[2]].input[0] == "p100_follow"
    (observed,) = [
        n
        for n in g.graph.node
        if n.name.startswith("benefit/") and n.op_type == "Gather" and n.input[0] == "features"
    ]
    assert observed.input[1] == prod[switch.input[2]].input[1]
    switch.input[1] = observed.output[0]
    onnx.checker.check_model(g, full_check=True)
    onnx.save(g, dst)


def prepare(root, primary, reg, c):
    script = Path(__file__).resolve()
    checked_receipt(primary / "frozen.json")
    root.mkdir(parents=True, exist_ok=False)
    dest = root / script.name
    dest.write_bytes(script.read_bytes())
    registered(
        dict(
            design="Post-primary direct-score audit. Keep the exact current or harmonic selector, frozen P97 fallback, state and phase. Replace only the selected reverse magnitude with the input magnitude. Direct and native paired/clean panels and all 16 stereo rechecks retained. Compare reversal with this same-mask removal of enhancement; keep the original decision. No tuning or updates.",
            hashes={
                str(p): sha256_file(p)
                for p in (dest, primary / "frozen.json", primary / "registration.json")
            },
        ),
        root / "registration.json",
    )
    markers = []
    for s, o, a in itertools.product(c["schedules"], c["origins"], ARMS):
        src = primary / "graphs" / s / a / o / "diagnostic.onnx"
        old = Path(reg["p97"]) / "graphs" / s / "spectral" / o / "diagnostic.onnx"
        d = root / "graphs" / s / a / o
        d.mkdir(parents=True)
        f = d / "diagnostic.onnx"
        patch_graph(src, f)
        normal, new, follow = (session_for(p) for p in (src, f, old))
        rng = np.random.default_rng(100)
        switches = 0
        for ch in (1, 2):
            state = np.zeros((ch, normal.get_inputs()[-1].shape[-1]), np.float32)
            for hop in range(16):
                x = rng.uniform(-130, -5, (ch, 2, 1, 129)).astype("f")
                args = dict(
                    features=x,
                    context=rng.random((ch, 1, 1538), dtype=np.float32),
                    condition=np.tile(np.float32([1.0, 0.75, hop > 1]), (ch, 1, 1)),
                    state=state,
                )
                base, _ = follow.run(None, {**args, "state": state[:, :-130].copy()})
                orig, state = normal.run(None, args)
                blank, ns = new.run(None, args)
                np.testing.assert_array_equal(state, ns)
                np.testing.assert_array_equal(blank[:, 1], orig[:, 1])
                changed = orig[:, 0] != base[:, 0]
                # An unchanged reverse can round to the original at an FP32 tie.
                assert np.all((blank[:, 0] == base[:, 0]) | (blank[:, 0] == x[:, 0]))
                np.testing.assert_array_equal(blank[:, 0][changed], x[:, 0][changed])
                switches += int(changed.sum())
        registered(dict(synthetic_switched=switches, parent=str(src)), d / "check.json")
        mark = d / "complete.json"
        receipt([f, d / "check.json"], mark)
        markers.append(mark)
    receipt([root / "registration.json", *markers], root / "frozen.json")


def audit(root, primary, reg, c, workers):
    checked_receipt(root / "frozen.json")
    files = []
    rows = []
    for s in c["schedules"]:
        fits = read(primary / f"fit-{s}.json")
        samples = []
        for o, slot, source, n, y, f, v, x, _, scale in grids(primary, reg, c, s, "transfer"):
            for a in ARMS:
                switch = (x @ np.array(fits[o]["coefs"][a]) > 0) & (scale > 0)
                for mode, choice in (("reverse", v), ("abstain", 0.0)):
                    change = np.where(switch, choice, f)
                    q = np.sum((change - y) ** 2, axis=1) / n
                    scores = dict(
                        paired_rms=float(np.sqrt(q[0])),
                        clean_rms=float(np.sqrt(q[1])),
                        paired_power=float(q[0]),
                        clean_power=float(q[1]),
                        paired_applied_power=float(np.sum(change[0] ** 2) / n),
                    )
                    samples.append(
                        dict(case=slot, source=source, path=f"{o}/{a}/{mode}", scores=scores)
                    )
        summaries = {
            f"{o}/{a}": strict_paired_recordings(samples, f"{o}/{a}/reverse", f"{o}/{a}/abstain")
            for o, a in itertools.product(fits, ARMS)
        }
        f1 = root / f"direct-{s}.json"
        f2 = root / f"cases-{s}.json"
        registered(summaries, f1)
        registered(samples, f2)
        files.extend((f1, f2))
    models = {
        f"{s}/{a}_abstain/{o}": str(root / "graphs" / s / a / o / "diagnostic.onnx")
        for s, o, a in itertools.product(c["schedules"], c["origins"], ARMS)
    }
    cases = {}
    tasks = []
    for role, panel in (("paired", c["probes"]), ("clean", c["probes"]), ("aac", c["aac"])):
        for case in panel:
            cases[case["id"] + "-" + role] = case
            tasks.append((root, Path(reg["p96"]), Path(c["p94"]), c["binary"], models, case, role))
    with ProcessPoolExecutor(workers) as pool:
        marks = list(pool.map(render, tasks))
    for m in marks:
        rows += read(m.parent / "scores.json")
        p = primary / "native" / m.parent.name
        checked_receipt(p / "complete.json")
        rows.extend(
            r
            for r in read(p / "scores.json")
            if r["path"].split("/")[1:2] in (["current"], ["harmonic"])
        )
    for s, o, (co, role) in itertools.product(c["schedules"], c["origins"], COHORTS):
        selected = [r for r in rows if eligible(r, cases, s, co, role)]
        cell = {
            stage: {
                a: strict_paired_recordings(
                    selected, f"{s}/{a}/{o}/{stage}", f"{s}/{a}_abstain/{o}/{stage}"
                )
                for a in ARMS
            }
            for stage in ((POLICY,) if role == "aac" else (POLICY, "raw"))
        }
        f = root / "assessment" / s / o / co / (role + ".json")
        f.parent.mkdir(parents=True, exist_ok=True)
        registered(cell, f)
        files.append(f)
    assert len(marks) == 176
    receipt(marks, root / "native-cases.json")
    receipt([*files, root / "native-cases.json", root / "frozen.json"], root / "complete.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "score"))
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    primary = a.primary.resolve()
    root = primary / "abstention"
    reg = read(primary / "registration.json")
    c = read(Path(reg["p96"]) / "registration.json")
    torch.set_num_threads(1)
    if a.mode == "prepare":
        return prepare(root, primary, reg, c)
    if Path(__file__).resolve().parent != root:
        raise ValueError("use the sealed ablation source")
    verify(read(root / "registration.json")["hashes"])
    checked_receipt(primary / "complete.json")
    audit(root, primary, reg, c, a.workers)


if __name__ == "__main__":
    main()
