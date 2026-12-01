"""P93 matched support and temporal-target continuations on native magnitude frames."""

import argparse
import fcntl
import itertools
import math
import traceback
from functools import partial
from pathlib import Path
from statistics import mean, median

import torch

from evaluation.editable_support import feature_batches
from evaluation.longform_review import history_files
from evaluation.reporting import sha256_file
from evaluation.spectral_training import adam_update
from models.complex_synthesis import complex_features, synthesize
from models.editable_change import ARMS, change_risk, fusion_inputs
from models.fused_spectrum import phase_objective
from models.raw_hf_shape import hf_shape_risk
from models.restoration_head import predict_budget
from scripts.audit_fused_spectrum import snapshot
from scripts.audit_phase_routing import exact
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_fused_level_change import REGION, load_arm
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import WEIGHT, batch_pool, clips_for
from scripts.run_spectral_attribution import catalogs
from scripts.run_temporal_hf_shape import train
from scripts.run_window_factorial import update as window_update

REPLAY = "long_absolute"


def prepare(root, prior, evidence):
    if (root / "registration.json").exists():
        cfg = read(root / "registration.json")
        if (cfg["p92"], cfg["evidence"]) != (str(prior), str(evidence)):
            raise ValueError("existing registration has different inputs")
        verify(cfg["hashes"])
        receipt(
            [root / "registration.json", prior / "complete.json", evidence / "complete.json"],
            root / "prepared.json",
        )
        return
    for p in (
        prior / "complete.json",
        prior / "freeze-complete.json",
        prior / "inputs.json",
        prior / "renders.json",
        evidence / "complete.json",
    ):
        checked_receipt(p)
    c = read(prior / "registration.json")
    repo = Path(c["repository"])
    if list(map(str, catalogs(repo))) != c["evaluation_catalogs"] or any(
        str(p) not in c["hashes"]
        for p in set(history_files(repo / "data")) | set((repo / "data/catalogs").glob("*.jsonl"))
    ):
        raise ValueError("source reservations or connected-work inventory changed")
    verify(c["hashes"])
    frozen = read(prior / "frozen.json")
    hashes = {**c["hashes"], **frozen["hashes"], **read(prior / "renders.json")["files"]}
    files = [
        prior / (name + ".json")
        for name in ("complete", "registration", "frozen", "inputs", "renders")
    ]
    files.extend(
        evidence / (name + ".json")
        for name in ("complete", "support-inputs", "support-endpoints", "editable", "vector-probe")
    )
    for seed, origin in itertools.product(c["schedules"], c["origins"]):
        p = prior / "training" / seed / REPLAY / origin / "complete.json"
        checked_receipt(p)
        hashes.update(read(p)["files"])
        files.append(p)
    snapshot(root)
    files.extend(p for p in (root / "source").rglob("*") if p.is_file())
    hashes.update({str(p): sha256_file(p) for p in files})
    cfg = {
        **c,
        "version": "soundex-p93-editable-change-v1",
        "p92": str(prior),
        "evidence": str(evidence),
        "controls": frozen["models"],
        "hashes": hashes,
        "arms": [*ARMS, REPLAY],
        "primary": "editable_bins",
        "hypothesis": "Factor shared editable versus whole HF support and scalar versus signed-bin temporal change on the same native post-crossover magnitude grid. Retain original clean targets and the shared direct/raw/fused objective and static raw auxiliary.",
        "scale_rule": "Before updates, compute unweighted gradient norms on all 32 four-batch TRAIN groups at both starting parents for each schedule. Independently scale each arm's median group norm to the weighted P92 long absolute median over that same population. No cross-schedule or assessment audio. Effects include this registered scale rule.",
        "budget": "Two parent checkpoints, two inherited schedules, four crossed arms plus exact P92 long absolute replay; 32 persistent Adam updates per trajectory; all endpoints frozen before review.",
        "gate": "In all eight native paired TRAIN cells require lower shape_change_power and hf_attack_error_rms than both P92 long_absolute and editable_scalar, whole-HF post-DSP hf_magnitude_error_rms no greater than long_absolute, and pre-OLA editable-bin fused magnitude RMS lower than P91 fused (the comparator for the P92 gain). Require defined measures on every registered source. Descriptive relative errors and bootstrap intervals separate. No substitution or additional works after a failed screen.",
        "review": "Raw OLA and normal Rust scores on all original 80 TRAIN crops paired and clean, native 16 exposed stereo AAC works. Aggregate by source before 2000 seed-71 resamples, report four simple effects and interactions, own/cross and adverse recordings. Check actual signed risks against independent Rust fused-frame traces at all own endpoints; inherited P67 diagnostic PCM-scale discrepancy bound 2e-5. Report first-step and total parameter displacement.",
    }
    registered(cfg, root / "registration.json")
    receipt(
        [root / "registration.json", prior / "complete.json", evidence / "complete.json"],
        root / "prepared.json",
    )


def paired_prediction(model, b, ctx, x):
    pair = ~b["identity"].bool()
    view = {k: b[k][pair] for k in ("rate", "active", "cutoff")}
    view["x"] = x
    return predict_budget(model, view, ctx[pair])[0], view["rate"]


def calibrate(root, c, seed):
    checked_receipt(root / f"features-{seed}.json")
    plan = read(root / "features" / seed / "plan.json")
    if plan["parent"] != sha256_file(Path(c["p92"]) / "registration.json") or plan[
        "previous"
    ] != sha256_file(Path(c["evidence"]) / "support-inputs.json"):
        raise ValueError("native target population and calibration registration differ")
    bank = c["schedules"][seed]
    clips = clips_for(root, c, seed, "inputs")
    old = read(Path(c["calibration_evidence"]) / "window-population.json")
    parent_models = {o: load_arm(root, c, seed, o, "parent") for o in c["origins"]}
    groups = {}
    for offset in range(0, len(bank), 4):
        items = batch_pool(bank[offset : offset + 4], clips)
        features = feature_batches(root, Path(c["prior"]), c, seed, offset, items)
        for origin, model in parent_models.items():
            params = list(model.parameters())
            gradients = {}
            for (obj, ctx), (x, t, w) in zip(items, features, strict=True):
                pred, rates = paired_prediction(model, obj.batch, ctx, x)
                actual, truth = fusion_inputs(pred, x, t, w)
                for arm in ARMS:
                    risk = change_risk(actual, truth, w, rates, arm)
                    gg = torch.autograd.grad(
                        risk.mean() / len(items),
                        params,
                        allow_unused=True,
                        retain_graph=arm != ARMS[-1],
                    )
                    vec = torch.cat(
                        [
                            (torch.zeros_like(p) if g is None else g).flatten().double()
                            for g, p in zip(gg, params, strict=True)
                        ]
                    )
                    gradients[arm] = gradients.get(arm, 0) + vec
            key = f"{seed}/{origin}/{offset // 4:02d}"
            norms = {k: float(v.norm()) for k, v in gradients.items()}
            norms[REPLAY] = old[key]["norms"]["evaluation_absolute"]
            if not all(math.isfinite(t) and t > 0 for t in norms.values()):
                raise ValueError("undefined TRAIN calibration norm")
            groups[key] = dict(
                norms=norms,
                cosine=float(
                    gradients["editable_scalar"]
                    @ gradients["editable_bins"]
                    / norms["editable_scalar"]
                    / norms["editable_bins"]
                ),
            )
    if len(groups) != 64:
        raise ValueError("incomplete calibration population")
    norms = {k: median(g["norms"][k] for g in groups.values()) for k in (*ARMS, REPLAY)}
    weight = c["calibration"][seed]["weights"][REPLAY]
    registered(
        dict(
            groups=groups,
            median_norms=norms,
            weights={a: weight * norms[REPLAY] / norms[a] for a in ARMS},
        ),
        root / f"scales-{seed}.json",
    )
    receipt(
        [root / "prepared.json", root / f"features-{seed}.json", root / f"scales-{seed}.json"],
        root / f"calibrated-{seed}.json",
    )


def update(model, opt, arm, batches, features, *, weights, prior_weights):
    if arm == REPLAY:
        return window_update(
            model, opt, arm, batches, [f[0] for f in features], weights=prior_weights
        )
    history = []

    def backward():
        for (obj, ctx), (x, truth, mask) in zip(batches, features, strict=True):
            b = obj.batch
            common = phase_objective(predict_budget(model, b, ctx)[0], b, include_fused=True)
            pred, rates = paired_prediction(model, b, ctx, x)
            raw = synthesize(complex_features(pred))[:, REGION]
            static = hf_shape_risk(
                raw, b["clean_wave"][~b["identity"].bool()][:, REGION], rates
            ).mean()
            a, t = fusion_inputs(pred, x, truth, mask)
            change = change_risk(a, t, mask, rates, arm).mean()
            loss = common + 0.5 * WEIGHT * static + weights[arm] * change
            (loss / len(batches)).backward()
            history.append([float(v.detach()) for v in (common, static, change, loss)])
        return mean(row[-1] for row in history)

    step = adam_update(model.parameters(), opt, backward)
    return {
        **step,
        **dict(
            zip(
                ("common", "static", "change", "risk"),
                map(mean, zip(*history, strict=True)),
                strict=True,
            )
        ),
    }


def freeze(root, c):
    models = dict(c["controls"])
    files = [root / "prepared.json"]
    movement = {}
    for seed in c["schedules"]:
        files.extend((root / f"calibrated-{seed}.json", root / f"train-{seed}.json"))
        for origin, arm in itertools.product(c["origins"], c["arms"]):
            key = f"{seed}/{arm}/{origin}"
            directory = root / "training" / key
            files.append(directory / "complete.json")
            s = torch.load(directory / "endpoint.pth", weights_only=False, map_location="cpu")
            parent = torch.load(
                c["origins"][origin]["path"], weights_only=False, map_location="cpu"
            )["model"]
            endpoint = sum(
                (v.double() - parent[k].double()).square().sum() for k, v in s["model"].items()
            ).sqrt()
            movement[key] = dict(
                first_l2=s["steps"][0]["actual_displacement_l2"],
                parent_l2=float(endpoint),
                step_l2=[z["actual_displacement_l2"] for z in s["steps"]],
            )
            if arm == REPLAY:
                old = Path(c["p92"]) / "training" / key
                ref = torch.load(old / "endpoint.pth", weights_only=False, map_location="cpu")
                for k in ("model", "optimizer"):
                    exact(s[k], ref[k])
                if s["steps"] != ref["steps"] or sha256_file(
                    directory / "diagnostic.onnx"
                ) != sha256_file(old / "diagnostic.onnx"):
                    raise ValueError("P92 exact replay failed")
            else:
                models[key] = str(directory / "diagnostic.onnx")
    for file in files:
        checked_receipt(file)
    registered(
        dict(
            models=models,
            hashes={p: sha256_file(Path(p)) for p in models.values()},
            exact_replays=4,
            movement=movement,
        ),
        root / "frozen.json",
    )
    receipt([*files, root / "frozen.json"], root / "freeze-complete.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "calibrate", "train", "freeze", "review"))
    for k in ("output", "prior", "evidence"):
        p.add_argument("--" + k, type=Path, required=k == "output")
    p.add_argument("--seed", choices=("851", "852"))
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    if a.mode == "prepare" and not (a.prior and a.evidence):
        p.error("prepare requires --prior and --evidence")
    if a.mode in ("calibrate", "train") and not a.seed:
        p.error("schedule required")
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    tag = a.mode + ("-" + a.seed if a.seed else "")
    with (root / (tag + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if a.mode == "prepare":
                return prepare(root, a.prior.resolve(), a.evidence.resolve())
            checked_receipt(root / "prepared.json")
            c = read(root / "registration.json")
            verify(c["hashes"])
            if list(map(str, catalogs(Path(c["repository"])))) != c["evaluation_catalogs"]:
                raise ValueError("reservation drift")
            src = Path(__file__).resolve().parents[1]
            for path in (root / "source/training").rglob("*.py"):
                if (
                    sha256_file(src / path.relative_to(root / "source/training"))
                    != c["hashes"][str(path)]
                ):
                    raise ValueError("registered source drift")
            if a.mode == "calibrate":
                return calibrate(root, c, a.seed)
            if a.mode == "train":
                for s in c["schedules"]:
                    checked_receipt(root / f"calibrated-{s}.json")
                return train(
                    root,
                    c,
                    a.seed,
                    arms=c["arms"],
                    feature_provider=partial(feature_batches, root),
                    updater=partial(
                        update,
                        weights=read(root / f"scales-{a.seed}.json")["weights"],
                        prior_weights=c["calibration"][a.seed]["weights"],
                    ),
                )
            if a.mode == "freeze":
                return freeze(root, c)
            from scripts.review_editable_change import review

            review(root, c, a.workers)
        except BaseException:
            registered(dict(traceback=traceback.format_exc()), root / (tag + "-failure.json"))
            raise


if __name__ == "__main__":
    main()
