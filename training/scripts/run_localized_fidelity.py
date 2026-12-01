"""P96 matched clean-original supervision under localized native HF fusion."""

import argparse
import fcntl
import itertools
import traceback
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from evaluation.longform_review import history_files
from evaluation.native_shape_inputs import paired_features
from evaluation.reporting import sha256_file
from evaluation.rust_bridge import read_sxa
from evaluation.spectral_training import adam_update
from models.fused_spectrum import phase_objective
from models.hf_output_objective import hf_output_risks
from models.hf_window_objective import window_level_risk
from models.localized_fidelity import clean_errors, role_waves
from models.raw_hf_shape import hf_shape_risk
from models.restoration_head import predict_budget
from scripts.audit_crossover_attribution import METRICS, replay
from scripts.audit_fused_spectrum import snapshot
from scripts.audit_phase_routing import continued
from scripts.run_anchored_pilot import verify
from scripts.run_causal_study import atomic_save
from scripts.run_consistency_followup import read, registered
from scripts.run_editable_change import REPLAY
from scripts.run_fused_level_change import REGION
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import WEIGHT, batch_pool, clips_for
from scripts.run_spectral_attribution import catalogs
from scripts.run_temporal_hf_shape import train

ARMS = ("hf_control", "hf_clean")
POLICY = "phase-only-hf"
CLEAN_METRICS = (METRICS[0], "full_pcm_error_rms")


def prepare(root, prior, localized):
    root.mkdir(parents=True, exist_ok=False)
    c = read(prior / "registration.json")
    repo = Path(c["repository"])
    if list(map(str, catalogs(repo))) != c["evaluation_catalogs"] or any(
        str(p) not in c["hashes"]
        for p in set(history_files(repo / "data")) | set((repo / "data/catalogs").glob("*.jsonl"))
    ):
        raise ValueError("reservation or training-source inventory drift")
    verify(c["hashes"])
    evidence = [prior / "complete.json", prior / "inputs.json", localized / "complete.json"]
    for path in evidence:
        checked_receipt(path)
    binary = localized / "assets/soundex-context-replay"
    verify(read(localized / "registration.json")["hashes"])
    hashes = {**c["hashes"], **read(prior / "inputs.json")["files"]}
    snapshot(root)
    evidence += [
        binary,
        prior / "registration.json",
        localized / "registration.json",
        repo / "docs/studies/crossover-attribution-p95.md",
        *(root / "source").rglob("*"),
    ]
    starts, scales = {}, {}
    for seed in c["schedules"]:
        starts[seed] = {}
        sp = prior / f"scales-{seed}.json"
        checked_receipt(prior / f"calibrated-{seed}.json")
        scales[seed] = read(sp)["weights"]
        evidence.append(sp)
        for origin, info in c["origins"].items():
            d = prior / "training" / seed / "output_joint" / origin
            checked_receipt(d / "complete.json")
            hashes.update(read(d / "complete.json")["files"])
            saved = torch.load(info["path"], weights_only=False, map_location="cpu")
            frozen = torch.load(d / "endpoint.pth", weights_only=False, map_location="cpu")
            path = root / "starts" / seed / (origin + ".pth")
            path.parent.mkdir(exist_ok=True, parents=True)
            atomic_save({**saved, "model": frozen["model"], "optimizer": frozen["optimizer"]}, path)
            starts[seed][origin] = dict(path=str(path), graph=str(d / "diagnostic.onnx"))
            evidence.append(path)
    hashes.update({str(p): sha256_file(p) for p in evidence if p.is_file()})
    config = {
        k: c[k]
        for k in (
            "repository",
            "schedules",
            "origins",
            "calibration",
            "coverage",
            "probes",
            "aac",
            "prior",
            "manifests",
            "detector",
            "evaluation_catalogs",
        )
    }
    config.update(
        version="soundex-p96-localized-clean-v1",
        p94=str(prior),
        localized=str(localized),
        binary=str(binary),
        control_graphs={"identity_dsp": c["controls"]["identity_dsp"]},
        hashes=hashes,
        starts=starts,
        scales=scales,
        arms=ARMS,
        policy=POLICY,
        hypothesis="The P95 policy recovers temporal paired gains but increases clean errors. Test whether explicit clean final-output HF magnitude and whole-PCM RMS supervision recovers clean fidelity on the same localized policy while preserving paired restoration. P52/P53 supervised pre-fusion raw HF power with an adapter. P96 holds the post-fusion localized paired path fixed and updates the complete P94 graph.",
        budget="Two P94 output_joint parent seeds on each of two original crop schedules. Matched 32-step continuations, inherited Adam moments, equal exposure. Repeated crop bank diagnoses early optimization and adds no new source duration.",
        objective="Keep the original common direct/raw/current-fused objective, raw static loss and P94 term coefficients. Route paired envelope, magnitude and movement auxiliaries through P95 localized final PCM. Only hf_clean adds 0.5 times P94 magnitude coefficient times the sum of clean HF magnitude RMS and full PCM RMS, both in absolute PCM units. No tuning, fitted clean scale or score selection.",
        correspondence="Before updates check first/last groups for both roles and every own parent, after freeze check every own trained endpoint. Raw/current/HF-only score-region PCM versus native, existing P67 limits 2^-14 peak and 2e-5 RMS. Score actual Rust output for quality.",
        gate="All eight own/cross cells. Candidate hf_clean under localized policy vs frozen P94 current must reduce paired shape change and attack, not increase paired HF magnitude or either clean RMS. Under the same localized policy vs trained hf_control require both clean RMS lower and no higher paired magnitude, shape change or attack. All required recording values defined. Report frozen localized parent contrast, untouched/identity, raw mono, amount of intervention, exposed AAC, and source bootstrap intervals with 2000 draws seed 71. No listening or release qualification.",
    )
    registered(config, root / "registration.json")
    receipt([root / "registration.json"], root / "prepared.json")


def feature_pair(root, prior, c, seed, first, items):
    paired = paired_features(prior, c, seed, first, items)
    clean = paired_features(root, c, seed, first, items, clean=True)
    return list(zip(paired, clean, strict=True))


def collect(root, c, seed):
    bank = c["schedules"][seed]
    clips = clips_for(root, c, seed, "train")
    for offset in range(0, len(bank), 4):
        items = batch_pool(bank[offset : offset + 4], clips)
        paired_features(root, c, seed, offset, items, clean=True, collect=True)
    paths = sorted((root / "features" / seed).glob("*.npz"))
    if len(paths) != len(bank):
        raise ValueError("incomplete clean features")
    receipt(paths, root / f"features-{seed}.json")


def update(model, optimizer, arm, batches, features, *, scales, base):
    rows = []

    def backward():
        for (obj, ctx), (x, clean_x) in zip(batches, features, strict=True):
            b = obj.batch
            common = phase_objective(predict_budget(model, b, ctx)[0], b, include_fused=True)
            waves, ref, rate = role_waves(model, b, ctx, x, clean=False)
            static = hf_shape_risk(waves["raw"], ref, rate).mean()
            envelope = window_level_risk(waves[POLICY], ref, rate, REPLAY).mean()
            mag, movement = (v.mean() for v in hf_output_risks(waves[POLICY], ref, rate))
            risk = common + 0.5 * WEIGHT * static + base * envelope
            risk = risk + scales["magnitude"] * mag + scales["movement"] * movement
            with torch.set_grad_enabled(arm == "hf_clean"):
                clean, ref, rate = role_waves(model, b, ctx, clean_x, clean=True)
                hf, pcm = (v.mean() for v in clean_errors(clean[POLICY], ref, rate))
            if arm == "hf_clean":
                risk = risk + 0.5 * scales["magnitude"] * (hf + pcm)
            (risk / len(batches)).backward()
            rows.append(
                [
                    float(v.detach())
                    for v in (common, static, envelope, mag, movement, hf, pcm, risk)
                ]
            )
        return mean(row[-1] for row in rows)

    actual = adam_update(model.parameters(), optimizer, backward)
    return {
        **actual,
        **dict(
            zip(
                (
                    "common",
                    "static",
                    "envelope",
                    "magnitude",
                    "movement",
                    "clean_hf",
                    "clean_pcm",
                    "risk",
                ),
                map(mean, zip(*rows, strict=True)),
                strict=True,
            )
        ),
    }


@torch.no_grad()
def correspondence(root, c, seed, before):
    bank = c["schedules"][seed]
    clips = clips_for(root, c, seed, "train")
    recorded = []
    for offset in (0, len(bank) - 4):
        items = batch_pool(bank[offset : offset + 4], clips)
        features = feature_pair(root, Path(c["prior"]), c, seed, offset, items)
        for origin, start in c["starts"][seed].items():
            for arm in ("parent",) if before else ARMS:
                model, _ = continued(
                    torch.load(start["path"], map_location="cpu", weights_only=False)
                )
                graph = start["graph"]
                if not before:
                    d = root / "training" / seed / arm / origin
                    model.load_state_dict(
                        torch.load(d / "endpoint.pth", map_location="cpu", weights_only=False)[
                            "model"
                        ]
                    )
                    graph = str(d / "diagnostic.onnx")
                for i, ((obj, ctx), xs) in enumerate(zip(items, features, strict=True), offset):
                    for clean, x in zip((False, True), xs, strict=True):
                        role = "clean" if clean else "paired"
                        waves, ref, rates = role_waves(
                            model, obj.batch, ctx, x, clean=clean, both=True
                        )
                        for j in range(len(ref)):
                            case = f"{seed}-{i:03d}-{j}"
                            src = Path(c["p94"]) / "inputs" / case / (role + ".sxa")
                            actual_ref, sr = read_sxa(src.with_name("clean.sxa"))
                            np.testing.assert_array_equal(
                                ref[j].numpy(), actual_ref[REGION.start - 128 : -256, 0]
                            )
                            if int(rates[j].item()) != sr:
                                raise ValueError("reference rate changed")
                            normal, meta = replay(c["binary"], graph, src, "current", "stages")
                            raw = np.array(
                                [h["dsp"][0]["raw_ola"] for h in meta["traces"]], dtype=np.float32
                            ).reshape(-1, 1)
                            hf, _ = replay(c["binary"], graph, src, POLICY, None)
                            for tag, native in (("raw", raw), ("current", normal), (POLICY, hf)):
                                diff = waves[tag][j].double().numpy() - native[REGION, 0]
                                recorded.append(
                                    dict(
                                        case=case,
                                        role=role,
                                        origin=origin,
                                        arm=arm,
                                        stage=tag,
                                        peak=float(np.abs(diff).max()),
                                        rms=float(np.sqrt(np.mean(diff**2))),
                                    )
                                )
    name = ("preflight" if before else "endpoint") + "-" + seed
    path = root / (name + ".json")
    registered(recorded, path)
    if len(recorded) != (480 if before else 960) or not all(
        r["peak"] <= 2**-14 and r["rms"] <= 2e-5 for r in recorded
    ):
        raise ValueError("native correspondence failed")
    receipt([path], root / (name + "-complete.json"))


def freeze(root, c):
    files = []
    graphs = {}
    for seed, origin, arm in itertools.product(c["schedules"], c["origins"], ARMS):
        d = root / "training" / seed / arm / origin
        checked_receipt(d / "complete.json")
        checked_receipt(root / f"train-{seed}.json")
        files.append(d / "complete.json")
        graphs[f"{seed}/{arm}/{origin}"] = str(d / "diagnostic.onnx")
    registered(
        dict(models=graphs, hashes={p: sha256_file(Path(p)) for p in graphs.values()}),
        root / "frozen.json",
    )
    receipt([*files, root / "frozen.json", root / "prepared.json"], root / "freeze-complete.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=("prepare", "features", "preflight", "train", "freeze", "endpoint")
    )
    for k in ("output", "prior", "localized"):
        p.add_argument("--" + k, type=Path, required=k == "output")
    p.add_argument("--seed", choices=("851", "852"))
    a = p.parse_args()
    root = a.output.resolve()
    if a.mode == "prepare":
        return prepare(root, a.prior.resolve(), a.localized.resolve())
    torch.set_num_threads(1)
    if a.mode != "freeze" and not a.seed:
        p.error("schedule required")
    tag = a.mode + ("-" + a.seed if a.seed else "")
    with (root / (tag + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            c = read(root / "registration.json")
            checked_receipt(root / "prepared.json")
            verify(c["hashes"])
            if (
                list(map(str, catalogs(Path(c["repository"])))) != c["evaluation_catalogs"]
                or Path(__file__).resolve().parents[1] != root / "source/training"
            ):
                raise ValueError("registered source or inventory changed")
            if a.mode == "features":
                return collect(root, c, a.seed)
            if a.mode == "freeze":
                return freeze(root, c)
            checked_receipt(root / f"features-{a.seed}.json")
            if a.mode in ("preflight", "endpoint"):
                if a.mode == "endpoint":
                    checked_receipt(root / "freeze-complete.json")
                return correspondence(root, c, a.seed, a.mode == "preflight")
            for seed in c["schedules"]:
                checked_receipt(root / f"preflight-{seed}-complete.json")
            origins = c["starts"][a.seed]
            train(
                root,
                {**c, "origins": origins},
                a.seed,
                arms=ARMS,
                updater=partial(
                    update,
                    scales=c["scales"][a.seed],
                    base=c["calibration"][a.seed]["weights"][REPLAY],
                ),
                feature_provider=partial(feature_pair, root),
            )
        except BaseException:
            registered(dict(traceback=traceback.format_exc()), root / (tag + "-failure.json"))
            raise


if __name__ == "__main__":
    main()
