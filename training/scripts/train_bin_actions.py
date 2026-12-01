"""Fit matched P102 conditional cost predictors and freeze all native graph endpoints."""

import argparse
import io
import itertools
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper

from evaluation.head_export import session_for
from evaluation.reporting import sha256_file
from evaluation.reversal_export import append_head
from models.bin_action import ARMS, BinActionHead, action_indices
from scripts.run_consistency_followup import read, registered
from scripts.run_longform_review import checked_receipt, receipt

EPOCHS, BATCH = 16, 4096


def freeze_script(root, name):
    """Keep dependent stages independently reproducible when added after data registration."""
    import shutil

    src = Path(__file__).with_name(name)
    dest = root / "procedures" / name
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        shutil.copyfile(src, dest)
    if sha256_file(src) != sha256_file(dest):
        raise ValueError("registered procedure differs")
    return dest


def net_from_checkpoint(path, arm):
    head = BinActionHead(arm)
    head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return head.eval()


def export_graph(source, d, head):
    d.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    inputs = (
        torch.full((2, 2, 1, 129), -40.0),
        torch.ones(2, 1, 3),
        torch.full((2, 2, 1, 129), -39.0),
        torch.ones(2, 130),
    )
    names = ["observed", "condition", "proposal", "memory", "adjusted", "updated"]
    torch.onnx.export(
        head,
        inputs,
        buf,
        input_names=names[:4],
        output_names=names[4:],
        dynamic_axes={n: {0: "channels"} for n in names},
        opset_version=17,
        dynamo=False,
    )
    p = d / "diagnostic.onnx"
    dim = append_head(source, buf.getvalue(), p)
    model = onnx.load(p)
    helper.set_model_props(
        model,
        {
            **{v.key: v.value for v in model.metadata_props},
            "soundex.study": "p102-causal-bin-action-" + head.arm,
        },
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, p)
    base, child = session_for(source), session_for(p)
    rng = np.random.default_rng(102)
    peak = 0.0
    count = 0
    for ch, rate in itertools.product((1, 2), (44100, 48000)):
        state = np.zeros((ch, dim + 130), np.float32)
        for i in range(8):
            if i == 5:
                state.fill(0)
            obs = rng.uniform(-140, 0, (ch, 2, 1, 129)).astype("f")
            obs[:, 1] = rng.uniform(-np.pi, np.pi, obs[:, 1].shape)
            if i == 2:
                obs[0, 0] = -200.0
            cond = np.tile(np.float32([rate / 48000, 0.75, i not in (0, 3)]), (ch, 1, 1))
            kwargs = dict(
                features=obs,
                context=rng.random((ch, 1, 1538), dtype=np.float32),
                condition=cond,
                state=state,
            )
            f, old = base.run(None, {**kwargs, "state": state[:, :dim].copy()})
            actual, state = child.run(None, kwargs)
            data = [torch.from_numpy(v) for v in (obs, cond, f, kwargs["state"][:, dim:])]
            with torch.no_grad():
                ref, mem = head(*data)
                idx = head.select(*data).numpy()
            np.testing.assert_array_equal(actual[:, 1], f[:, 1])
            np.testing.assert_array_equal(state[:, :dim], old)
            np.testing.assert_array_equal(state[:, dim:], mem.numpy())
            np.testing.assert_array_equal(actual[:, 0][idx == 0], f[:, 0][idx == 0])
            check = (idx == 1) | ((idx == 2) & (head.arm == "same_mask"))
            np.testing.assert_array_equal(actual[:, 0][check], obs[:, 0][check])
            np.testing.assert_allclose(actual, ref.numpy(), rtol=1e-6, atol=5e-5)
            peak = max(peak, float(np.max(abs(actual - ref.numpy()))))
            count += actual[:, 0].size
    f = d / "export.json"
    registered(
        dict(predictions=count, synthetic_hops=32, max_db=peak, unchanged_phase_and_state=True), f
    )
    receipt([f, p], d / "complete.json")


def bank(root, reg, s, o):
    parts = []
    values = []
    clean = []
    counts = np.zeros((2, 2), np.int64)
    only = 0
    for t in reg["fit"]:
        if t["seed"] != s:
            continue
        d = root / "bank" / s / t["slot"]
        checked_receipt(d / "complete.json")
        with np.load(d / (o + ".npz")) as z:
            for i, role in enumerate(("paired", "clean")):
                x = z[role + "_x"]
                parts.append(x)
                values.append(z[role + "_data"])
                clean.append(np.full(len(x), bool(i)))
                counts[i] += z[role + "_counts"]
            only += int(z["paired_only"])
    return (
        torch.from_numpy(np.concatenate(parts)),
        torch.from_numpy(np.concatenate(values)),
        torch.from_numpy(np.concatenate(clean)),
        dict(eligible_movable=counts.tolist(), compressed_only=only),
    )


@torch.no_grad()
def fit_metrics(head, x, values, clean, weights):
    total = 0.0
    role_sums = np.zeros((2, 5))
    choices = np.zeros((2, 3), np.int64)
    for start in range(0, len(x), 65536):
        sl = slice(start, start + 65536)
        est = head.estimate(x[sl]).double()
        f, v, y, power = values[sl].T
        total += float((weights[sl] * (est - y).square()).sum())
        chosen = action_indices(est, f, v, head.arm)
        k = torch.where(chosen == 2, v, torch.where(chosen == 1, 0, f))
        charge = (f - y).square() * power
        after = (k - y).square() * power
        minimum = torch.minimum(charge, y.square() * power)
        if head.arm == "three":
            minimum = torch.minimum(minimum, (v - y).square() * power)
        for i, mask in enumerate((~clean[sl], clean[sl])):
            benefit = (charge - after)[mask]
            role_sums[i] += np.array(
                [
                    charge[mask].sum(),
                    after[mask].sum(),
                    minimum[mask].sum(),
                    benefit.clamp_min(0).sum(),
                    (-benefit).clamp_min(0).sum(),
                ]
            )
            choices[i] += torch.bincount(chosen[mask], minlength=3).numpy()
    return dict(
        weighted_risk=total / len(x),
        movable_bins_costs=role_sums.tolist(),
        action_counts=choices.tolist(),
    )


def fit_cell(task):
    root, reg, s, o = task
    torch.set_num_threads(1)
    d = root / "fits" / s / o
    d.mkdir(parents=True, exist_ok=True)
    if (d / "complete.json").exists():
        checked_receipt(d / "complete.json")
        return d / "complete.json"
    x, values, clean, coverage = bank(root, reg, s, o)
    center = x.mean(0)
    spread = x.std(0, unbiased=False).clamp_min(1e-4)
    files = []
    logs = {}
    for arm in ("two", "three"):
        torch.manual_seed(102)
        head = BinActionHead(arm)
        head.center.copy_(center)
        head.spread.copy_(spread)
        f, v, y, power = values.T
        w = (f if arm == "two" else f - v).abs() * power
        if not torch.isfinite(values).all() or not torch.isfinite(x).all() or not (w > 0).all():
            raise ValueError("nonfinite or immobile training bin")
        weights = (w / w.mean()).float()
        before = fit_metrics(head, x, values, clean, weights)
        opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.0001)
        rng = torch.Generator().manual_seed(102)
        steps = math.ceil(len(x) / BATCH) * EPOCHS
        epoch_rows = []
        step = 0
        for epoch in range(EPOCHS):
            order = torch.randperm(len(x), generator=rng)
            running = 0.0
            for idx in order.split(BATCH):
                lr = 0.0001 + 0.0009 * 0.5 * (1 + math.cos(math.pi * step / max(1, steps - 1)))
                opt.param_groups[0]["lr"] = lr
                pred = head.estimate(x[idx])
                loss = (weights[idx] * (pred - y[idx].float()).square()).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
                opt.step()
                running += float(loss.detach()) * len(idx)
                step += 1
            epoch_rows.append(dict(epoch=epoch + 1, step=step, mean_online_risk=running / len(x)))
        head.eval()
        if step != steps:
            raise ValueError("incomplete trajectory")
        logs[arm] = dict(
            coverage=coverage,
            bins=len(x),
            trainable=sum(p.numel() for p in head.parameters()),
            steps=steps,
            epochs=epoch_rows,
            initial=before,
            endpoint=fit_metrics(head, x, values, clean, weights),
        )
        p = d / (arm + ".pth")
        torch.save(head.state_dict(), p)
        files.append(p)
    f = d / "trajectories.json"
    registered(logs, f)
    files.append(f)
    for arm in ARMS:
        head = net_from_checkpoint(d / (("two" if arm == "two" else "three") + ".pth"), arm)
        dest = root / "graphs" / s / arm / o
        export_graph(Path(reg["graphs"][s][o]), dest, head)
        files.append(dest / "complete.json")
    receipt(files, d / "complete.json")
    return d / "complete.json"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("register", "fit"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    root = a.output.resolve()
    if a.mode == "register":
        source = freeze_script(root, Path(__file__).name)
        return receipt([source, root / "registration.json"], root / "train-procedure.json")
    if Path(__file__).resolve().parent != root / "procedures":
        raise ValueError("run frozen training procedure")
    checked_receipt(root / "bank-complete.json")
    checked_receipt(root / "train-procedure.json")
    reg = read(root / "registration.json")
    with ProcessPoolExecutor(a.workers) as pool:
        files = list(
            pool.map(fit_cell, [(root, reg, s, o) for s, gs in reg["graphs"].items() for o in gs])
        )
    for f in files:
        checked_receipt(f)
    if len(files) != 4:
        raise ValueError("missing frozen endpoints")
    graphs = sorted((root / "graphs").rglob("diagnostic.onnx"))
    if len(graphs) != 16:
        raise ValueError("missing exported controls")
    receipt(
        [
            *files,
            *graphs,
            root / "registration.json",
            root / "train-procedure.json",
            root / "bank-complete.json",
        ],
        root / "frozen.json",
    )


if __name__ == "__main__":
    main()
