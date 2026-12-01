"""P92 matched post-fusion HF window and reference-normalization continuations."""

import argparse
import fcntl
import itertools
import math
import traceback
from functools import partial
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from evaluation.longform_review import history_files
from evaluation.native_shape_inputs import paired_features
from evaluation.reporting import sha256_file
from evaluation.spectral_training import adam_update
from models.fused_spectrum import phase_objective
from models.hf_window_objective import ARMS, window_level_risk
from models.raw_hf_shape import hf_shape_risk
from models.restoration_head import predict_budget
from scripts.audit_fused_spectrum import snapshot
from scripts.audit_phase_routing import exact
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_fused_level_change import REGION, load_arm, placed_waves
from scripts.run_fused_level_change import update as original_update
from scripts.run_hf_level_change import EXTRA
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import WEIGHT, batch_pool, clips_for
from scripts.run_spectral_attribution import catalogs
from scripts.run_temporal_hf_shape import train


def coefficients(records, c):
    expected = {
        f"{seed}/{origin}/{i:02d}"
        for seed in c["schedules"]
        for origin in c["origins"]
        for i in range(32)
    }
    if set(records) != expected:
        raise ValueError("incomplete frozen parent/group gradient population")
    result = {}
    for seed in c["schedules"]:
        groups = [v["norms"] for k, v in records.items() if k.startswith(seed + "/")]
        norms = {k: median(row[k] for row in groups) for k in groups[0]}
        if not all(math.isfinite(z) and z > 0 for row in groups for z in row.values()):
            raise ValueError("undefined scale calibration")
        absolute = EXTRA * norms["train_normalized"] / norms["train_absolute"]
        result[seed] = dict(
            groups=len(groups),
            median_norms=norms,
            weights={a: EXTRA if normalized else absolute for a, (_, normalized) in ARMS.items()},
        )
    return result


def prepare(root, prior, evidence):
    for f in ("complete", "prepared", "renders", "inputs", "freeze-complete"):
        checked_receipt(prior / (f + ".json"))
    checked_receipt(evidence / "complete.json")
    c = read(prior / "registration.json")
    repo = Path(c["repository"])
    inventory = set(history_files(repo / "data")) | set((repo / "data/catalogs").glob("*.jsonl"))
    if list(map(str, catalogs(repo))) != c["evaluation_catalogs"] or any(
        str(p) not in c["hashes"] for p in inventory
    ):
        raise ValueError("evaluation reservation or connected-work inventory changed")
    verify(c["hashes"])
    if read(evidence / "isolation.json")["registration"] != sha256_file(
        prior / "registration.json"
    ):
        raise ValueError("source isolation audit and parent study differ")
    frozen = read(prior / "frozen.json")
    hashes = {**c["hashes"], **frozen["hashes"], **read(prior / "renders.json")["files"]}
    required = [
        prior / "registration.json",
        prior / "complete.json",
        prior / "frozen.json",
        prior / "inputs.json",
        evidence / "complete.json",
        evidence / "isolation.json",
        evidence / "window-population.json",
        repo / "docs/studies/fused-level-change-p91.md",
    ]
    for f in required:
        if (
            f.parent == evidence
            and f.name != "complete.json"
            and str(f) not in read(evidence / "complete.json")["files"]
        ):
            raise ValueError("unsealed P91 calibration or isolation artifact")
    for seed, origin in itertools.product(c["schedules"], c["origins"]):
        marker = prior / "training" / seed / "fused" / origin / "complete.json"
        checked_receipt(marker)
        hashes.update(read(marker)["files"])
        required.append(marker)
    snapshot(root)
    required.extend(p for p in (root / "source").rglob("*") if p.is_file())
    hashes.update({str(p): sha256_file(p) for p in required})
    cfg = {
        k: c[k]
        for k in (
            "repository",
            "schedules",
            "manifests",
            "origins",
            "prior",
            "p89",
            "p90",
            "binary",
            "detector",
            "coverage",
            "evaluation_catalogs",
            "probes",
            "aac",
        )
    }
    cfg.update(
        version="soundex-p92-window-factorial-v1",
        p91=str(prior),
        calibration_evidence=str(evidence),
        hashes=hashes,
        controls=frozen["models"],
        calibration=coefficients(read(evidence / "window-population.json"), c),
        arms=list(ARMS),
        hypothesis="At fixed post-fusion placement, longer evaluation windows and absolute original-reference RMS change temporal support and example weighting. Separate both effects and their paired interaction.",
        scale_rule="Normalize only the unit conversion. For each schedule, use its 32 TRAIN groups at both frozen parents. Take the median short-window normalized gradient norm divided by the median short-window absolute norm. Multiply 0.0625 by this fixed factor for BOTH absolute arms. Both normalized arms retain 0.0625. No coefficient per parent or per FFT size. No evaluation or cross-schedule gradient contributes.",
        budget="16 complete 32-update continuations, four objectives at two parents and two schedules. Base direct/raw/fused and paired raw shape 0.125 are shared. Repeat P91 fused controls exactly, compare all models after every endpoint is frozen.",
        gate="Primary long_absolute fixed before training. On every one of eight native paired TRAIN parent/schedule/subset cells require lower level-change, rise and fall RMS than full static; no greater static shape, shape-change power or calibrated attack RMS than full static; lower level-change RMS than P91 fused. All sources defined. Apply the same seven checks descriptively to both other interventions. No post-hoc substitution, ranking or early stopping. New evaluation reservation only after an all-cell primary pass.",
        review="All registered own/cross paired and clean mono TRAIN, and all 16 exposed physical stereo AAC cases, recording means with 2000-bootstrap seed 71. Raw and native paths, all simple factorial contrasts and paired difference-in-differences. Retain controls, all adverse recordings and undefined scores, magnitude/coherent error, per-corpus strata, treatment power versus dry, and first/endpoint Adam displacement.",
    )
    registered(cfg, root / "registration.json")
    receipt(
        [root / "registration.json", prior / "complete.json", evidence / "complete.json"],
        root / "prepared.json",
    )


def update(model, opt, arm, batches, features, *, weights):
    if arm == "fused":
        return original_update(model, opt, arm, batches, features)
    history = []

    def backward():
        for (obj, ctx), x in zip(batches, features, strict=True):
            b = obj.batch
            pred, _ = predict_budget(model, b, ctx)
            common = phase_objective(pred, b, include_fused=True)
            raw, final, ref, rates = placed_waves(model, b, ctx, x)
            static = hf_shape_risk(raw, ref, rates).mean()
            level = window_level_risk(final, ref, rates, arm).mean()
            risk = common + 0.5 * WEIGHT * static + weights[arm] * level
            (risk / len(batches)).backward()
            history.append([float(z.detach()) for z in (common, static, level, risk)])
        return mean(r[-1] for r in history)

    step = adam_update(model.parameters(), opt, backward)
    return {
        **step,
        **dict(
            zip(
                ("common", "static", "level", "risk"),
                map(mean, zip(*history, strict=True)),
                strict=True,
            )
        ),
    }


@torch.no_grad()
def correspondence(root, c, *, before):
    p90, p91 = Path(c["p90"]), Path(c["p91"])
    rows = []
    fits = {}
    scores = {}
    for seed, bank in c["schedules"].items():
        clips = clips_for(root, c, seed, "preflight" if before else "review")
        for offset in (0, len(bank) - 4):
            batches = batch_pool(bank[offset : offset + 4], clips)
            features = paired_features(Path(c["prior"]), c, seed, offset, batches)
            for origin, arm in itertools.product(
                c["origins"], ("parent",) if before else (*ARMS, "shape", "level")
            ):
                old_arm = arm in ("shape", "level")
                model = load_arm(p91 if old_arm else root, c, seed, origin, arm)
                name = origin if before else f"{seed}/{arm}/{origin}"
                source = p90 if before or old_arm else (p91 if arm == "fused" else root)
                vals = []
                for i, ((obj, ctx), x) in enumerate(zip(batches, features, strict=True), offset):
                    raw, final, ref, rates = placed_waves(model, obj.batch, ctx, x)
                    vals.append(
                        {k: float(window_level_risk(final, ref, rates, k).mean()) for k in ARMS}
                    )
                    if old_arm:
                        continue
                    for j in range(len(final)):
                        case = f"{seed}-{i:03d}-{j}-paired"
                        d = source / "renders" / case
                        with np.load(d / name / "audio.npz") as data:
                            for stage, pred in (("raw", raw), ("normal", final)):
                                actual = torch.from_numpy(data[stage][:, 0])[None, REGION]
                                diff = (pred[j : j + 1] - actual).double()
                                sample_ref = ref[j : j + 1]
                                rate = rates[j : j + 1]
                                metrics = [
                                    float(
                                        window_level_risk(
                                            w, sample_ref.double(), rate, "long_absolute"
                                        )
                                    )
                                    for w in (pred[j : j + 1].double(), actual.double())
                                ]
                                label = "native" if stage == "normal" else "raw"
                                # Every score uses an independent FP64 implementation on Rust PCM.
                                if d not in scores:
                                    checked_receipt(d / "complete.json")
                                    scores[d] = {
                                        (r["path"], r["stage"]): r["scores"][
                                            "hf_dynamics_error_rms"
                                        ]
                                        for r in read(d / "scores.json")
                                    }
                                native_score = scores[d][name, label]
                                rows.append(
                                    dict(
                                        case=case,
                                        model=name,
                                        stage=stage,
                                        peak=float(diff.abs().max()),
                                        rms=float(diff.square().mean().sqrt()),
                                        proxy_risk=metrics[0],
                                        rust_risk=metrics[1],
                                        independent_risk=native_score,
                                    )
                                )
                fits[f"{seed}/{origin}/{arm}/{offset}"] = {
                    k: mean(v[k] for v in vals) for k in ARMS
                }
    tag = "preflight" if before else "endpoint"
    registered(rows, root / (tag + "-correspondence.json"))
    registered(fits, root / (tag + "-fit.json"))
    if not all(
        np.isfinite(
            list(r[k] for k in ("rms", "peak", "proxy_risk", "rust_risk", "independent_risk"))
        ).all()
        and r["peak"] <= 2**-14
        and r["rms"] <= 2e-5
        and np.isclose(r["rust_risk"], r["independent_risk"], rtol=1e-10, atol=1e-15)
        for r in rows
    ):
        raise ValueError(
            "registered PCM bounds or independent calibrated RMS correspondence failed"
        )
    receipt(
        [root / (tag + "-correspondence.json"), root / (tag + "-fit.json")],
        root / (tag + "-complete.json"),
    )


def freeze(root, c):
    models = dict(c["controls"])
    prior = Path(c["p91"])
    files = [root / "prepared.json", root / "preflight-complete.json"]
    for seed in c["schedules"]:
        files.append(root / f"train-{seed}.json")
        for origin, arm in itertools.product(c["origins"], ARMS):
            key = f"{seed}/{arm}/{origin}"
            d = root / "training" / key
            files.append(d / "complete.json")
            if arm == "fused":
                old = prior / "training" / key
                new_state, old_state = (
                    torch.load(p / "endpoint.pth", map_location="cpu", weights_only=False)
                    for p in (d, old)
                )
                for k in ("model", "optimizer"):
                    exact(new_state[k], old_state[k])
                if new_state["steps"] != old_state["steps"] or sha256_file(
                    d / "diagnostic.onnx"
                ) != sha256_file(old / "diagnostic.onnx"):
                    raise ValueError("P91 control reproduction failed")
            else:
                models[key] = str(d / "diagnostic.onnx")
    for f in files:
        checked_receipt(f)
    registered(
        dict(
            models=models,
            hashes={p: sha256_file(Path(p)) for p in models.values()},
            p91_reproductions=4,
        ),
        root / "frozen.json",
    )
    receipt([*files, root / "frozen.json"], root / "freeze-complete.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "preflight", "train", "freeze", "review"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prior", type=Path)
    p.add_argument("--evidence", type=Path)
    p.add_argument("--seed", choices=("851", "852"))
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    root = a.output.resolve()
    if a.mode == "prepare":
        if not (a.prior and a.evidence):
            p.error("prepare requires --prior and --evidence")
        root.mkdir(parents=True, exist_ok=False)
    if a.mode == "train" and not a.seed:
        p.error("train requires --seed")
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
            for file in (root / "source/training").rglob("*.py"):
                if (
                    sha256_file(src / file.relative_to(root / "source/training"))
                    != c["hashes"][str(file)]
                ):
                    raise ValueError("frozen source drift")
            if a.mode == "preflight":
                correspondence(root, c, before=True)
            elif a.mode == "train":
                checked_receipt(root / "preflight-complete.json")
                train(
                    root,
                    c,
                    a.seed,
                    arms=ARMS,
                    updater=partial(update, weights=c["calibration"][a.seed]["weights"]),
                )
            elif a.mode == "freeze":
                freeze(root, c)
            else:
                from scripts.review_window_factorial import review

                review(root, c, a.workers)
        except BaseException:
            registered({"traceback": traceback.format_exc()}, root / (tag + "-failure.json"))
            raise


if __name__ == "__main__":
    main()
