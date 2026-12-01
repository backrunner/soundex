"""P88 matched raw-output magnitude shape continuations and prospective reservation."""

import argparse
import fcntl
import itertools
import json
import traceback
from collections import Counter
from pathlib import Path

import torch

from data.broad_coverage import BoundedEnvelopeClips
from data.causal_study import load_sources
from evaluation.adapter_runtime import export
from evaluation.longform_review import (
    aliases,
    digest,
    history_files,
    publisher_evidence,
    source_candidates,
)
from evaluation.native_shape_inputs import extract, paired_features
from evaluation.reporting import sha256_file
from evaluation.rust_bridge import write_sxa
from evaluation.spectral_training import adam_update
from evaluation.trainability_audit import assert_reserved_isolation
from models.complex_synthesis import complex_features, synthesize
from models.fused_spectrum import BURN, phase_objective
from models.multires_spectrum import supervised_waves
from models.raw_hf_shape import hf_shape_risk
from models.restoration_head import predict_budget
from scripts.audit_context_deployment import unpack_trace
from scripts.audit_fused_spectrum import snapshot
from scripts.audit_phase_routing import continued, exact
from scripts.audit_phase_transport import execute
from scripts.run_anchored_pilot import verify
from scripts.run_band_capacity_training import update as control_update
from scripts.run_band_training import jsonl
from scripts.run_causal_study import atomic_save
from scripts.run_consistency_followup import read, registered
from scripts.run_continuation_factorial import batch_pool
from scripts.run_endpoint_transport import prepare_pairs
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_schedule_replication import STEPS
from scripts.run_spectral_attribution import catalogs

WEIGHT = 0.25


def closure(keys, bridges):
    blocked = set(keys)
    before = -1
    while before != len(blocked):
        before = len(blocked)
        for component in bridges:
            if component & blocked:
                blocked.update(component)
    return blocked


def reserve(masters, histories, universe):
    eligible, _ = source_candidates(masters, histories)
    bridges = {frozenset(aliases(r)) for r in universe}
    used = closure({k for p in histories for r in jsonl(p) for k in aliases(r)}, bridges)
    pool = [
        {**r, "evaluation_rights_evidence": publisher_evidence(r)}
        for r in eligible
        if r["source_quality"]["channels"] == 2 and not aliases(r) & used
    ]
    count = len(pool)
    chosen, authors, genres = [], Counter(), Counter()
    while pool and len(chosen) < 16:
        row = min(
            pool,
            key=lambda r: (
                genres[r["genre"]],
                authors[r["author"]],
                digest([88, r["audio_sha256"]]),
            ),
        )
        chosen.append(row)
        authors[row["author"]] += 1
        genres[row["genre"]] += 1
        protected = closure(aliases(row), bridges)
        pool = [r for r in pool if not aliases(r) & protected]
    if len(chosen) != 16:
        raise ValueError("sixteen historically isolated stereo works required")
    return chosen, count


def prepare(root, prior):
    checked_receipt(prior / "complete.json")
    p87 = read(prior / "registration.json")
    p85 = Path(p87["p85"])
    checked_receipt(p85 / "freeze-complete.json")
    old = read(p85 / "registration.json")
    repo = Path(old["repository"])
    history = history_files(repo / "data")
    inventory = sorted(set(history) | set((repo / "data/catalogs").glob("*.jsonl")))
    universe = list({frozenset(aliases(r)): r for p in inventory for r in jsonl(p)}.values())
    sources, count = reserve(
        jsonl(repo / "data/catalogs/current-approved.jsonl"), history, universe
    )
    reserved_paths = catalogs(repo)
    rows, manifests = load_sources(list(map(Path, old["manifests"])))
    banks = {s: b["fresh"] for s, b in old["schedules"].items()}
    selected = {s["row_id"] for b in banks.values() for group in b for s in group}
    reserved = sources + [r for p in reserved_paths for r in jsonl(p)]
    assert_reserved_isolation([rows[k] for k in selected], universe, reserved)
    reference = {}
    hashes = {**manifests, **{str(p): sha256_file(p) for p in inventory}}
    for seed, origin in itertools.product(banks, old["origins"]):
        d = p85 / "training" / seed / "fresh" / origin
        checked_receipt(d / "complete.json")
        reference[f"{seed}/{origin}"] = str(d / "endpoint.pth")
        hashes.update(read(d / "complete.json")["files"])
    for r in sources:
        hashes[r["path"]] = r["audio_sha256"]
        hashes[r["source_metadata_path"]] = sha256_file(Path(r["source_metadata_path"]))
    for path in [old[k] for k in ("binary", "detector", "ffmpeg", "profile")] + list(
        old["control_graphs"].values()
    ):
        hashes[path] = old["hashes"][path]
    for e in old["origins"].values():
        hashes[e["path"]] = e["sha256"]
    for p in [
        prior / "complete.json",
        p85 / "registration.json",
        repo / "docs/studies/endpoint-transport-p87.md",
        repo / "docs/evaluation-protocol.md",
    ]:
        hashes[str(p)] = sha256_file(p)
    snapshot(root)
    hashes.update({str(p): sha256_file(p) for p in (root / "source").rglob("*") if p.is_file()})
    verify(hashes)
    catalog = root / "evaluation-catalog.jsonl"
    with catalog.open("x") as f:
        for row in sources:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    c = {
        k: old[k]
        for k in (
            "repository",
            "manifests",
            "binary",
            "ffmpeg",
            "profile",
            "detector",
            "origins",
            "control_graphs",
        )
    }
    c.update(
        version="soundex-p88-raw-hf-shape-native-input-v2",
        hashes=hashes,
        sources=sources,
        schedules=banks,
        eligible=count,
        coverage={seed: old["coverage"][seed + "/fresh"] for seed in banks},
        weight=WEIGHT,
        threshold="Descriptive replicated direction. Require lower means for both original-reference native MR and HF SC in every matched cell and report all paired intervals, HF shape, signed spectral dynamics, positive attacks, calibrated error, clean/coherent/stereo tradeoffs. No automatic promotion or retrospective threshold.",
        budget="Two P74 magnitude parents x P85 fresh schedules 851 and 852 x canonical control or paired-only shape. 32 steps each, four 4:1 music/speech batches/step with parallel identity roles. This tests the previously observed 32-step regression, not convergence or a capacity ceiling. Reproduce P85 control optimizer/model and history exactly. Freeze all eight endpoints before scoring.",
        treatment="Fixed 0.25 multiplier on a Rust-input raw-OLA auxiliary inside the paired half of the objective. Mean HF reference-energy-weighted half squared chord on normalized magnitudes augmented with a shared reference floor coordinate. FFT 256/1024/2048, >=8 kHz as a single band, calibrated one-sided FFT, existing full-reference relative/absolute power floors. No weight search. Direct, raw/fused common loss, optimizer, identity weight and deployment unchanged.",
        isolation="16 stereo works absent by connected file/decoded PCM/work aliases from processed and archived manifests and historical run catalogs including previous evaluation reservations. Balance catalog genre then author then stable hash. Rate/crop as P87. Equal recording weights, three compressed codecs per original plus clean. Both parents, historical legacy, untreated and true identity DSP. No independent artist or human claims.",
        measurements="All 16 x three compressed codecs and clean, ten seconds native. All MP3 and clean 512-hop prefixes with raw Rust stages and exact prefix correspondence. Protocol v2 recording bootstrap 2000/71. Retain calibrated squared magnitude error split into level and frequency distribution at each FFT before averaging. Compare shape minus matched control first, then each vs named comparators. Fixed common objective on first and last training draw groups with the same complete warmup. No intermediate selection.",
        controls=reference,
        evaluation_catalogs=sorted(map(str, [*reserved_paths, catalog])),
        prior=str(prior),
    )
    registered(c, root / "registration.json")
    receipt([root / "registration.json", catalog], root / "prepared.json")


def clips_for(root, c, seed, tag):
    rows, _ = load_sources(list(map(Path, c["manifests"])))
    used = {s["row_id"] for group in c["schedules"][seed] for s in group}
    return BoundedEnvelopeClips(
        {k: rows[k] for k in used}, Path(c["detector"]), root / "cache" / tag / seed, capacity=80
    )


def native_raw(model, b, context, mask, features):
    view = {k: b[k][mask] for k in ("rate", "active", "cutoff")}
    view["x"] = features
    prediction, _ = predict_budget(model, view, context[mask])
    return synthesize(complex_features(prediction))[:, BURN * 128 : -128]


def parts(model, objective, context, features):
    b = objective.batch
    prediction, _ = predict_budget(model, b, context)
    common = phase_objective(prediction, b, include_fused=True)
    paired = ~b["identity"].bool()
    raw = native_raw(model, b, context, paired, features)
    ref = b["clean_wave"][paired, BURN * 128 : -128]
    extra = hf_shape_risk(raw, ref, b["rate"][paired]).mean()
    return common, extra


def shape_update(model, items, optimizer, features):
    values = []

    def backward():
        for (obj, ctx), x in zip(items, features, strict=True):
            base, extra = parts(model, obj, ctx, x)
            total = base + 0.5 * WEIGHT * extra
            (total / len(items)).backward()
            values.append([float(v.detach()) for v in (base, extra, total)])
        return sum(r[2] for r in values) / len(values)

    update = adam_update(model.parameters(), optimizer, backward)
    return {
        **update,
        "common_before": sum(r[0] for r in values) / len(values),
        "shape_before": sum(r[1] for r in values) / len(values),
    }


@torch.no_grad()
def preflight(root, c):
    checks = []
    for seed, bank in c["schedules"].items():
        obj, ctx = batch_pool(bank[:1], clips_for(root, c, seed, "preflight"))[0]
        b = obj.batch
        for origin, parent in c["origins"].items():
            model, _ = continued(torch.load(parent["path"], weights_only=False, map_location="cpu"))
            prediction, _ = predict_budget(model, b, ctx)
            _, ref = supervised_waves(prediction, b)
            for role in (0, 5):
                d = root / "preflight" / seed / origin / str(role)
                d.mkdir(parents=True)
                rate = int(b["rate"][role].item())
                write_sxa(d / "input.sxa", b["pcm"][role].numpy(), rate)
                _, report = execute(
                    c["binary"], c["control_graphs"][origin], d / "input.sxa", d / "rust", "stages"
                )
                trace = unpack_trace(report)["prediction"]
                region = slice(BURN * 128, -128)
                native = torch.tensor([h["dsp"][0]["raw_ola"] for h in report["traces"]]).reshape(
                    1, -1
                )[:, region]
                replay = synthesize(complex_features(trace))[:, region]
                target = ref[role : role + 1]
                x = torch.from_numpy(
                    extract(c["binary"], c["control_graphs"]["identity_dsp"], b["pcm"][role], rate)
                )[None]
                if not torch.equal(x, unpack_trace(report)["features"]):
                    raise ValueError("feature extraction varies by model")
                fit = native_raw(model, b, ctx, slice(role, role + 1), x)
                records = {}
                for name, wave in [
                    ("training", fit),
                    ("traced_predictions", replay),
                    ("rust", native),
                ]:
                    diff = (wave - native).double()
                    records[name] = {
                        "risk": float(
                            hf_shape_risk(wave, target, b["rate"][role : role + 1]).item()
                        ),
                        "max": float(diff.abs().max()),
                        "rms": float(diff.square().mean().sqrt()),
                    }
                checks.append({"schedule": seed, "origin": origin, "role": role, "values": records})
    registered(checks, root / "preflight.json")
    if any(z["max"] > 2**-14 or z["rms"] > 2e-5 for r in checks for z in r["values"].values()):
        raise ValueError("training/native preflight exceeds existing PCM correspondence bounds")
    receipt(
        [root / "preflight.json", *[p for p in (root / "preflight").rglob("*") if p.is_file()]],
        root / "preflight-complete.json",
    )


def train(root, c, seed):
    bank = c["schedules"][seed]
    if len(bank) != 4 * STEPS:
        raise ValueError("incomplete canonical schedule")
    clips = clips_for(root, c, seed, "train")
    models = {}
    for arm, origin in itertools.product(("control", "shape"), c["origins"]):
        saved = torch.load(c["origins"][origin]["path"], weights_only=False, map_location="cpu")
        models[arm, origin] = (*continued(saved), [])
    for step in range(STEPS):
        items = batch_pool(bank[step * 4 : (step + 1) * 4], clips)
        features = paired_features(root, c, seed, step * 4, items, collect=True)
        for (arm, _), (model, opt, history) in models.items():
            history.append(
                control_update(model, items, opt)
                if arm == "control"
                else shape_update(model, items, opt, features)
            )
        if (step + 1) % 8 == 0:
            print(seed, "completed updates", step + 1, flush=True)
    files = []
    for (arm, origin), (model, opt, history) in models.items():
        d = root / "training" / seed / arm / origin
        d.mkdir(parents=True, exist_ok=False)
        path = d / "endpoint.pth"
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "steps": history}
        atomic_save(state, path)
        if arm == "control":
            historical = torch.load(
                c["controls"][seed + "/" + origin], map_location="cpu", weights_only=False
            )
            exact(state["model"], historical["model"])
            exact(state["optimizer"], historical["optimizer"])
            if history != historical["steps"]:
                raise ValueError("canonical control telemetry drift")
        parent = torch.load(c["origins"][origin]["path"], map_location="cpu", weights_only=False)
        if any(
            int(v["step"] - parent["optimizer"]["state"][k]["step"]) != STEPS
            or not all(torch.isfinite(v[n]).all() for n in ("exp_avg", "exp_avg_sq"))
            for k, v in state["optimizer"]["state"].items()
        ):
            raise ValueError("incomplete or nonfinite endpoint optimizer")
        export(model.eval(), d)
        receipt([path, d / "diagnostic.onnx", d / "report.json"], d / "complete.json")
        files.append(d / "complete.json")
    receipt(
        [*files, *sorted((root / "features" / seed).glob("*.npz"))],
        root / ("train-" + seed + ".json"),
    )


def freeze(root, c):
    models = dict(c["control_graphs"])
    files = []
    for seed in c["schedules"]:
        checked_receipt(root / ("train-" + seed + ".json"))
        for arm, origin in itertools.product(("control", "shape"), c["origins"]):
            label = f"{seed}/{arm}/{origin}"
            d = root / "training" / label
            checked_receipt(d / "complete.json")
            models[label] = str(d / "diagnostic.onnx")
            files.append(d / "complete.json")
    registered(
        {"models": models, "hashes": {p: sha256_file(Path(p)) for p in models.values()}},
        root / "frozen.json",
    )
    receipt(
        [
            root / "prepared.json",
            root / "pairs.json",
            root / "preflight-complete.json",
            root / "frozen.json",
            *files,
        ],
        root / "freeze-complete.json",
    )


def register_native_revision(root, original):
    checked_receipt(original / "prepared.json")
    checked_receipt(original / "pairs.json")
    old = read(original / "registration.json")
    verify(old["hashes"])
    failures = read(original / "preflight-failure.json")
    if "training/native preflight" not in failures["traceback"]:
        raise ValueError("expected the retained frontend mismatch")
    snapshot(root)
    c = dict(old)
    c["version"] = "soundex-p88-raw-hf-shape-native-input-v2"
    c["frontend_revision"] = (
        "Before optimizer steps, the original training input exceeded the PCM bounds on both 851 paired checks. Only the additive term now takes Rust physical input frame spectra. Keep the same fit samples, context, detector condition, detached history, reference, auxiliary definition, weight and matched controls. Use an identity graph to extract input features, verify graph independence and the same PCM bounds on the eight original checks. Use the original reservation and prepared pairs without replacement or scoring."
    )
    c["original_registration"] = str(original)
    kept = [
        original / n
        for n in (
            "prepared.json",
            "pairs.json",
            "cases.json",
            "preflight.json",
            "preflight-failure.json",
            "frontend-diagnosis.json",
            "registration.json",
            "evaluation-catalog.jsonl",
        )
    ]
    c["hashes"] = {
        **old["hashes"],
        **{str(p): sha256_file(p) for p in kept},
        **{str(p): sha256_file(p) for p in (root / "source").rglob("*") if p.is_file()},
    }
    registered(c, root / "registration.json")
    for name in ("pairs.json", "cases.json"):
        registered(read(original / name), root / name)
    receipt(
        [root / "registration.json", original / "evaluation-catalog.jsonl"], root / "prepared.json"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("prepare", "revise", "preflight", "pairs", "train", "freeze")
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--seed", choices=("851", "852"))
    args = parser.parse_args()
    root = args.output.resolve()
    torch.set_num_threads(1)
    if args.mode in ("prepare", "revise"):
        if not args.prior:
            parser.error("--prior is required for preparation")
        root.mkdir(parents=True, exist_ok=False)
    tag = args.mode + ("-" + args.seed if args.seed else "")
    with (root / (tag + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.mode in ("prepare", "revise"):
                (prepare if args.mode == "prepare" else register_native_revision)(
                    root, args.prior.resolve()
                )
                return
            checked_receipt(root / "prepared.json")
            c = read(root / "registration.json")
            if sorted(map(str, catalogs(Path(c["repository"])))) != c["evaluation_catalogs"]:
                raise ValueError("evaluation reservations changed")
            verify(c["hashes"])
            src = Path(c["repository"]) / "training"
            for copy in (root / "source/training").rglob("*.py"):
                if (
                    sha256_file(src / copy.relative_to(root / "source/training"))
                    != c["hashes"][str(copy)]
                ):
                    raise ValueError(f"registered source drift: {copy}")
            if args.mode == "pairs":
                prepare_pairs(root, c)
            elif args.mode == "preflight":
                preflight(root, c)
            elif args.mode == "train":
                if not args.seed:
                    parser.error("train requires --seed")
                checked_receipt(root / "pairs.json")
                checked_receipt(root / "preflight-complete.json")
                train(root, c, args.seed)
            else:
                freeze(root, c)
        except BaseException:
            registered({"traceback": traceback.format_exc()}, root / (tag + "-failure.json"))
            raise


if __name__ == "__main__":
    main()
