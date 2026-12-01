"""P91 fixed-budget placement comparison for the P90 HF level-change loss."""

import argparse
import fcntl
import itertools
import shutil
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from evaluation.native_shape_inputs import paired_features
from evaluation.reporting import sha256_file
from evaluation.spectral_training import adam_update
from models.complex_synthesis import complex_features, synthesize
from models.fused_spectrum import BURN, fused_stages, phase_objective, prepare_fusion
from models.hf_level_change import hf_change_risks
from models.raw_hf_shape import hf_shape_risk
from models.restoration_head import predict_budget
from scripts.audit_fused_spectrum import snapshot
from scripts.audit_phase_routing import continued, exact
from scripts.review_hf_level_change import assess, render
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_hf_level_change import EXTRA
from scripts.run_hf_level_change import update as raw_update
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import WEIGHT, batch_pool, clips_for
from scripts.run_spectral_attribution import catalogs
from scripts.run_temporal_hf_shape import train

REGION = slice(BURN * 128, -128)


def prepare(root, prior):
    for tag in ("prepared", "inputs", "freeze-complete", "renders", "complete"):
        checked_receipt(prior / (tag + ".json"))
    old = read(prior / "registration.json")
    repo = Path(old["repository"])
    if list(map(str, catalogs(repo))) != old["evaluation_catalogs"]:
        raise ValueError("repeat the connected-source isolation audit after a reservation change")
    verify(old["hashes"])
    frozen = read(prior / "frozen.json")
    hashes = {
        **old["hashes"],
        **frozen["hashes"],
        **read(prior / "inputs.json")["files"],
        **read(prior / "renders.json")["files"],
    }
    for seed, origin, arm in itertools.product(
        old["schedules"], old["origins"], ("level", "bins", "static")
    ):
        d = prior / "training" / seed / arm / origin / "complete.json"
        checked_receipt(d)
        hashes.update(read(d)["files"])
    snapshot(root)
    for p in (
        prior / "registration.json",
        prior / "frozen.json",
        repo / "docs/studies/hf-level-change-p90.md",
        *(p for p in (root / "source").rglob("*") if p.is_file()),
    ):
        hashes[str(p)] = sha256_file(p)
    verify(hashes)
    c = {
        k: old[k]
        for k in (
            "repository",
            "schedules",
            "manifests",
            "origins",
            "prior",
            "p89",
            "detector",
            "binary",
            "control_graphs",
            "coverage",
            "evaluation_catalogs",
            "probes",
            "aac",
            "weights",
        )
    }
    if c["weights"] != {"extra": EXTRA, "static": 0.5 * WEIGHT}:
        raise ValueError("P90 objective coefficients changed")
    c.update(
        version="soundex-p91-fused-level-change-v1",
        p90=str(prior),
        controls=frozen["models"],
        hashes=hashes,
        hypothesis="Moving only the added signed level-change risk from pre-DSP raw OLA to differentiable post-fusion final PCM may preserve the native level benefit lost in P90 magnitude and phase fusion. Keep full static on raw OLA, unchanged common direct/raw/fused loss and original lossless targets. The treatment has identical coefficients and inherited Adam state to P90 raw level.",
        budget="Two P74 parents x two complete P85 schedules x 32 steps x raw or fused placement. Reproduce all four P90 raw continuations including bitwise model, optimizer, telemetry and ONNX. Keep P90 frozen static, signed-bin, joint, parent, historical legacy, untreated and identity-DSP comparators. No endpoint selection or new recording exposure.",
        correspondence="Before updates compare raw and fused supervised PCM for both parents on all 80 first/last paired training slots to retained P90 actual Rust output. Require the existing P67 PCM limits of 2^-14 peak and 2e-5 RMS, show defined losses and per-case errors. Repeat on both trained raw and fused endpoints after freeze. Preserve failures separately from quality.",
        gate="On each of eight schedule/parent/subset cells require the five P90 mean directions vs full static (lower calibrated level-change, rise and fall RMS; no worse static shape or shape-change power), and lower calibrated native level-change RMS vs the matched raw level arm. All required scores defined. Use recording-weighted 2000-draw bootstrap seed 71, retain counterexamples, calibrated absolute errors, per-corpus, both stages, clean, stereo AAC recheck and amount of enhancement relative to untreated. No new reservations or perceptual conclusions in this diagnostic.",
    )
    registered(c, root / "registration.json")
    receipt(
        [root / "registration.json", prior / "prepared.json", prior / "complete.json"],
        root / "prepared.json",
    )


def placed_waves(model, b, ctx, features):
    paired = ~b["identity"].bool()
    view = {k: b[k][paired] for k in ("rate", "active", "cutoff", "mask", "dry")}
    view["x"] = features
    pred, _ = predict_budget(model, view, ctx[paired])
    raw = synthesize(complex_features(pred))
    final = fused_stages(pred, features, prepare_fusion(view))["final"]
    target = b["clean_wave"][paired].detach()
    if raw.shape != final.shape or raw.shape != target.shape:
        raise ValueError("unaligned deployment and lossless target waveforms")
    return raw[:, REGION], final[:, REGION], target[:, REGION], view["rate"]


def placed_terms(model, obj, ctx, features):
    b = obj.batch
    pred, _ = predict_budget(model, b, ctx)
    base = phase_objective(pred, b, include_fused=True)
    raw, final, target, rates = placed_waves(model, b, ctx, features)
    static = hf_shape_risk(raw, target, rates).mean()
    raw_level = hf_change_risks(raw, target, rates)[0].mean()
    final_level = hf_change_risks(final, target, rates)[0].mean()
    return base, static, raw_level, final_level


def update(model, opt, arm, batches, features):
    if arm == "level":
        return raw_update(model, opt, arm, batches, features)
    if arm != "fused":
        raise ValueError("unknown placement")
    history = []

    def backward():
        for (obj, ctx), feature in zip(batches, features, strict=True):
            base, static, raw_level, final_level = placed_terms(model, obj, ctx, feature)
            risk = base + 0.5 * WEIGHT * static + EXTRA * final_level
            (risk / len(batches)).backward()
            history.append(
                [float(v.detach()) for v in (base, static, raw_level, final_level, risk)]
            )
        return mean(r[-1] for r in history)

    step = adam_update(model.parameters(), opt, backward)
    return {
        **step,
        **dict(
            zip(
                ("common", "static", "raw_level", "final_level", "risk"),
                map(mean, zip(*history, strict=True)),
                strict=True,
            )
        ),
    }


def load_arm(root, c, seed, origin, arm):
    model, _ = continued(
        torch.load(c["origins"][origin]["path"], map_location="cpu", weights_only=False)
    )
    if arm != "parent":
        study = (
            Path(c["prior"])
            if arm in ("control", "shape")
            else (Path(c["p90"]) if arm == "bins" else root)
        )
        state = torch.load(
            study / "training" / seed / arm / origin / "endpoint.pth",
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(state["model"])
    return model


@torch.no_grad()
def fit_checks(root, c, *, before):
    """Check the tensor actually used in the loss on every registered fit probe."""
    results = []
    fit = {}
    prior = Path(c["p90"])
    for seed, bank in c["schedules"].items():
        clips = clips_for(root, c, seed, "preflight" if before else "review")
        for offset, group in ((0, "first"), (len(bank) - 4, "last")):
            batches = batch_pool(bank[offset : offset + 4], clips)
            features = paired_features(Path(c["prior"]), c, seed, offset, batches)
            for origin in c["origins"]:
                for arm in (
                    ("parent",)
                    if before
                    else ("parent", "shape", "control", "bins", "level", "fused")
                ):
                    model = load_arm(root, c, seed, origin, arm)
                    if not before:
                        vals = [
                            placed_terms(model, *item, x)
                            for item, x in zip(batches, features, strict=True)
                        ]
                        fit[f"{seed}/{group}/{origin}/{arm}"] = {
                            k: mean(map(float, col))
                            for k, col in zip(
                                ("common", "static", "raw_level", "final_level"),
                                zip(*vals, strict=True),
                                strict=True,
                            )
                        }
                    if not before and arm not in ("level", "fused"):
                        continue
                    label = origin if before else f"{seed}/{arm}/{origin}"
                    render_root = root if arm == "fused" else prior
                    for i, ((obj, ctx), x) in enumerate(
                        zip(batches, features, strict=True), offset
                    ):
                        raw, final, target, rates = placed_waves(model, obj.batch, ctx, x)
                        for j in range(len(raw)):
                            case = f"{seed}-{i:03d}-{j}-paired"
                            d = render_root / "renders" / case
                            checked_receipt(d / "complete.json")
                            with np.load(d / label / "audio.npz") as native:
                                for stage, proxy in (("raw", raw), ("normal", final)):
                                    actual = torch.from_numpy(native[stage][:, 0])[None, REGION]
                                    predicted = proxy[j : j + 1]
                                    diff = (predicted - actual).double()

                                    def risk(wave, j=j, target=target, rates=rates):
                                        return float(
                                            hf_change_risks(
                                                wave, target[j : j + 1], rates[j : j + 1]
                                            )[0].item()
                                        )

                                    results.append(
                                        dict(
                                            case=case,
                                            model=label,
                                            stage=stage,
                                            peak=float(diff.abs().max()),
                                            rms=float(diff.square().mean().sqrt()),
                                            proxy_level=risk(predicted),
                                            native_level=risk(actual),
                                        )
                                    )
    tag = "preflight" if before else "endpoint-correspondence"
    registered(results, root / (tag + ".json"))
    if any(
        r["peak"] > 2**-14
        or r["rms"] > 2e-5
        or not np.isfinite([r["proxy_level"], r["native_level"]]).all()
        for r in results
    ):
        raise ValueError(f"{tag} exceeds registered native correspondence bounds")
    receipt([root / (tag + ".json")], root / (tag + "-complete.json"))
    if not before:
        registered(fit, root / "common-fit.json")


def freeze(root, c):
    prior = Path(c["p90"])
    graphs = dict(c["controls"])
    files = [root / "prepared.json", root / "preflight-complete.json"]
    for seed in c["schedules"]:
        files.append(root / f"train-{seed}.json")
        for origin, arm in itertools.product(c["origins"], ("level", "fused")):
            label = f"{seed}/{arm}/{origin}"
            d = root / "training" / label
            files.append(d / "complete.json")
            if arm == "level":
                previous = prior / "training" / label
                a, b = (
                    torch.load(p / "endpoint.pth", map_location="cpu", weights_only=False)
                    for p in (d, previous)
                )
                for field in ("model", "optimizer"):
                    exact(a[field], b[field])
                if a["steps"] != b["steps"] or sha256_file(d / "diagnostic.onnx") != sha256_file(
                    previous / "diagnostic.onnx"
                ):
                    raise ValueError("P90 raw control failed exact reproduction")
            else:
                graphs[label] = str(d / "diagnostic.onnx")
    for p in files:
        checked_receipt(p)
    registered(
        dict(
            models=graphs,
            hashes={p: sha256_file(Path(p)) for p in graphs.values()},
            p90_raw_reproductions=4,
        ),
        root / "frozen.json",
    )
    receipt([*files, root / "frozen.json"], root / "freeze-complete.json")


def review(root, c, workers):
    checked_receipt(root / "freeze-complete.json")
    prior = Path(c["p90"])
    checked_receipt(prior / "inputs.json")
    graphs = read(root / "frozen.json")
    verify(graphs["hashes"])
    for p, expected in read(prior / "inputs.json")["files"].items():
        path = Path(p)
        if path.suffix == ".sxa":
            dest = root / path.relative_to(prior)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copyfile(path, dest)
            if sha256_file(dest) != expected:
                raise ValueError("retained TRAIN inputs differ")
    models = {k: v for k, v in graphs["models"].items() if "/fused/" in k}
    tasks = [
        (root, c["binary"], models, r, role, c["p89"])
        for r in c["probes"]
        for role in ("paired", "clean")
    ]
    tasks.extend((root, c["binary"], models, r, "aac", c["p89"]) for r in c["aac"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(render, tasks), 1):
            if i % 32 == 0:
                print("reviewed", i, "cases", flush=True)
    receipt(
        [
            root / "renders" / (r["id"] + "-" + role) / "complete.json"
            for _, _, _, r, role, _ in tasks
        ],
        root / "renders.json",
    )
    fit_checks(root, c, before=False)
    receipt(
        [
            root / "common-fit.json",
            root / "endpoint-correspondence-complete.json",
            prior / "inputs.json",
            *sorted((root / "inputs").rglob("*.sxa")),
        ],
        root / "inputs.json",
    )
    assess(root, c, treatment="fused", comparator="level", retained=prior)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "preflight", "train", "freeze", "review"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prior", type=Path)
    p.add_argument("--seed", choices=("851", "852"))
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    root = args.output.resolve()
    if args.mode == "prepare":
        if not args.prior:
            p.error("prepare requires --prior")
        root.mkdir(parents=True, exist_ok=False)
    if args.mode == "train" and not args.seed:
        p.error("train requires --seed")
    torch.set_num_threads(1)
    tag = args.mode + ("-" + args.seed if args.seed else "")
    with (root / (tag + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.mode == "prepare":
                return prepare(root, args.prior.resolve())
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
            if args.mode == "preflight":
                fit_checks(root, c, before=True)
            elif args.mode == "train":
                checked_receipt(root / "preflight-complete.json")
                train(root, c, args.seed, arms=("level", "fused"), updater=update)
            elif args.mode == "freeze":
                freeze(root, c)
            else:
                review(root, c, args.workers)
        except BaseException:
            registered({"traceback": traceback.format_exc()}, root / (tag + "-failure.json"))
            raise


if __name__ == "__main__":
    main()
