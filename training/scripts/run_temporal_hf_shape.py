"""Register and train the P89 adjacent-frame HF shape and weight-dilution arms."""

import argparse
import fcntl
import itertools
import json
import traceback
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from data.causal_study import load_sources
from evaluation.adapter_runtime import export
from evaluation.longform_review import aliases, history_files
from evaluation.native_shape_inputs import paired_features
from evaluation.reporting import sha256_file
from evaluation.rust_bridge import read_sxa
from evaluation.spectral_training import adam_update
from evaluation.trainability_audit import assert_reserved_isolation
from models.fused_spectrum import BURN, phase_objective
from models.raw_hf_shape import hf_shape_risks
from models.restoration_head import predict_budget
from scripts.audit_context_deployment import unpack_trace
from scripts.audit_fused_spectrum import snapshot
from scripts.audit_phase_routing import continued
from scripts.run_anchored_pilot import verify
from scripts.run_band_training import jsonl
from scripts.run_causal_study import atomic_save
from scripts.run_consistency_followup import read, registered
from scripts.run_continuation_factorial import batch_pool
from scripts.run_endpoint_transport import prepare_pairs
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import WEIGHT, clips_for, native_raw, reserve
from scripts.run_schedule_replication import STEPS
from scripts.run_spectral_attribution import catalogs

ARMS = ("half_static", "temporal")


def prepare(root, prior):
    for name in (
        "complete",
        "freeze-complete",
        "preflight-complete",
        "prepared",
        "train-851",
        "train-852",
    ):
        checked_receipt(prior / (name + ".json"))
    old = read(prior / "registration.json")
    repo = Path(old["repository"])
    history = history_files(repo / "data")
    inventory = sorted(set(history) | set((repo / "data/catalogs").glob("*.jsonl")))
    universe = list({frozenset(aliases(r)): r for p in inventory for r in jsonl(p)}.values())
    sources, eligible = reserve(
        jsonl(repo / "data/catalogs/current-approved.jsonl"), history, universe
    )
    rows, manifests = load_sources(list(map(Path, old["manifests"])))
    drawn = {s["row_id"] for bank in old["schedules"].values() for group in bank for s in group}
    assert_reserved_isolation(
        [rows[k] for k in drawn], universe, sources + [r for p in catalogs(repo) for r in jsonl(p)]
    )
    hashes = {**manifests, **{str(p): sha256_file(p) for p in inventory}}
    fit_files = {}
    for manifest in map(Path, old["manifests"]):
        for r in jsonl(manifest):
            if r["row_id"] in drawn:
                for role in ("clean", "degraded"):
                    fit_files[str(manifest.parent / r[role + "_path"])] = r[role + "_checksum"]
    hashes.update(fit_files)
    frozen = read(prior / "frozen.json")
    hashes.update(frozen["hashes"])
    for name in ("binary", "detector", "profile", "ffmpeg"):
        path = old[name]
        hashes[path] = old["hashes"][path]
    for origin in old["origins"].values():
        hashes[origin["path"]] = origin["sha256"]
    for seed, origin, arm in itertools.product(
        old["schedules"], old["origins"], ("shape", "control")
    ):
        marker = prior / "training" / seed / arm / origin / "complete.json"
        checked_receipt(marker)
        hashes.update(read(marker)["files"])
    for seed in old["schedules"]:
        hashes.update(read(prior / f"train-{seed}.json")["files"])
    hashes.update(read(prior / "preflight-complete.json")["files"])
    for r in sources:
        hashes[r["path"]] = r["audio_sha256"]
        hashes[r["source_metadata_path"]] = sha256_file(Path(r["source_metadata_path"]))
    snapshot(root)
    extra = [
        prior / "registration.json",
        prior / "frozen.json",
        repo / "docs/studies/raw-hf-shape-p88.md",
        repo / "docs/evaluation-protocol.md",
        *(p for p in (root / "source").rglob("*") if p.is_file()),
    ]
    hashes.update({str(p): sha256_file(p) for p in extra})
    verify(hashes)
    catalog = root / "evaluation-catalog.jsonl"
    with catalog.open("x") as f:
        for r in sources:
            f.write(json.dumps(r, sort_keys=True) + "\n")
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
            "schedules",
            "coverage",
        )
    }
    c.update(
        version="soundex-p89-temporal-hf-shape-v1",
        prior=str(prior),
        hashes=hashes,
        sources=sources,
        eligible=eligible,
        fit_files=len(fit_files),
        fit_rows=len(drawn),
        evaluation_catalogs=list(map(str, catalogs(repo))),
        controls=frozen["models"],
        objective="Original joint base plus the paired-role half times 0.25: canonical has no auxiliary, P88 static has 100% static, half_static has 50% static only, temporal has 50% static and 50% adjacent-frame normalized shape. Half-displacements, clean mean power of each adjacent pair, no cross-crop differences. Equal coefficients do not imply equal gradient magnitudes.",
        budget="Two frozen P74 parents with inherited Adam, both complete P85 fresh schedules, 32 steps with four 4:1 music/speech batches and parallel clean inputs. Reuse all eight frozen P88 control and shape endpoints. Freeze all eight additional endpoints before evaluation. No intermediate selection.",
        decision="On 16 new recordings, three codec means per work, require lower native ten-second hf_attack_relative and hf_spectral_dynamics for temporal versus full static in all four cells. Require lower hf_shape and hf_magnitude_error_rms versus original matched training in all four. To attribute a gain to temporal supervision, compare temporal versus half_static on the same two temporal rulers. Report intervals and adverse works independently. No release decision from numbers alone.",
        evaluation="Reapply P88 connected-work exclusion, reserve once, same genre/author/hash tie order and balanced sample rates. Full paired and clean strict v2. Contrast native and raw MP3/clean prefixes, frozen parents, legacy, untreated and identity DSP. Adjacent risk on fit and native outputs, calibrated RMS, phase magnitude/angle accounting. Bootstrap 2000/71. Use balanced 16-trial listening allocation, no automatic perceptual score.",
    )
    registered(c, root / "registration.json")
    receipt([root / "registration.json", catalog], root / "prepared.json")


def components(model, objective, context, features):
    b = objective.batch
    pred, _ = predict_budget(model, b, context)
    base = phase_objective(pred, b, include_fused=True)
    paired = ~b["identity"].bool()
    raw = native_raw(model, b, context, paired, features)
    ref = b["clean_wave"][paired, BURN * 128 : -128]
    static, temporal = hf_shape_risks(raw, ref, b["rate"][paired])
    return base, static.mean(), temporal.mean()


def update(model, optimizer, arm, batches, features):
    history = []

    def backward():
        for (obj, ctx), x in zip(batches, features, strict=True):
            base, static, temporal = components(model, obj, ctx, x)
            auxiliary = static + temporal if arm == "temporal" else static
            loss = base + 0.5 * WEIGHT * 0.5 * auxiliary
            (loss / len(batches)).backward()
            history.append([float(v.detach()) for v in (base, static, temporal, loss)])
        return mean(r[-1] for r in history)

    step = adam_update(model.parameters(), optimizer, backward)
    return {
        **step,
        **dict(
            zip(
                ("base", "static", "temporal", "objective"),
                map(mean, zip(*history, strict=True)),
                strict=True,
            )
        ),
    }


@torch.no_grad()
def preflight(root, c, risk_fn=hf_shape_risks):
    prior = Path(c["prior"])
    results = []
    for seed, bank in c["schedules"].items():
        batches = batch_pool(bank[:1], clips_for(root, c, seed, "correspondence"))
        obj, ctx = batches[0]
        stored = paired_features(prior, c, seed, 0, batches)[0]
        b = obj.batch
        for origin, parent in c["origins"].items():
            model, _ = continued(torch.load(parent["path"], weights_only=False, map_location="cpu"))
            for role in (0, 5):
                report = read(prior / "preflight" / seed / origin / str(role) / "rust/runtime.json")
                sl = slice(role, role + 1)
                x = unpack_trace(report)["features"]
                if role == 0 and not torch.equal(x, stored[:1]):
                    raise ValueError("paired fit features differ from native preflight")

                original, sample_rate = read_sxa(
                    prior / "preflight" / seed / origin / str(role) / "input.sxa"
                )
                if not np.array_equal(
                    original.reshape(-1), b["pcm"][role].numpy().reshape(-1)
                ) or sample_rate != int(b["rate"][role].item()):
                    raise ValueError("preflight PCM or rate drift")
                native = torch.tensor(
                    [hop["dsp"][0]["raw_ola"] for hop in report["traces"]]
                ).reshape(1, -1)[:, BURN * 128 : -128]
                fit = native_raw(model, b, ctx, sl, x)
                target = b["clean_wave"][sl, BURN * 128 : -128]
                diff = (fit - native).double()
                scores = {
                    name: [float(v.item()) for v in risk_fn(wave, target, b["rate"][sl])]
                    for name, wave in (("training", fit), ("native", native))
                }
                results.append(
                    dict(
                        seed=seed,
                        origin=origin,
                        role=role,
                        max=float(diff.abs().max()),
                        rms=float(diff.square().mean().sqrt()),
                        **scores,
                    )
                )
    registered(results, root / "preflight.json")
    if any(r["max"] > 2**-14 or r["rms"] > 2e-5 for r in results):
        raise ValueError("P67 raw PCM correspondence bounds exceeded")
    receipt(
        [root / "preflight.json", prior / "preflight-complete.json"],
        root / "preflight-complete.json",
    )


def train(root, c, seed, *, arms=ARMS, updater=update, feature_provider=paired_features):
    bank = c["schedules"][seed]
    if len(bank) != 4 * STEPS:
        raise ValueError("incomplete registered schedule")
    clips = clips_for(root, c, seed, "train")
    models = {}
    for arm, origin in itertools.product(arms, c["origins"]):
        state = torch.load(c["origins"][origin]["path"], weights_only=False, map_location="cpu")
        models[arm, origin] = (*continued(state), [])
    for offset in range(0, len(bank), 4):
        batches = batch_pool(bank[offset : offset + 4], clips)
        features = feature_provider(Path(c["prior"]), c, seed, offset, batches)
        for (arm, _), (model, opt, history) in models.items():
            history.append(updater(model, opt, arm, batches, features))
        if (offset + 4) % 32 == 0:
            print(seed, "completed updates", (offset + 4) // 4, flush=True)
    markers = []
    for (arm, origin), (model, opt, history) in models.items():
        d = root / "training" / seed / arm / origin
        d.mkdir(parents=True, exist_ok=False)
        parent = torch.load(c["origins"][origin]["path"], weights_only=False, map_location="cpu")
        state = dict(model=model.state_dict(), optimizer=opt.state_dict(), steps=history)
        for k, v in state["optimizer"]["state"].items():
            if int(v["step"] - parent["optimizer"]["state"][k]["step"]) != STEPS or not all(
                torch.isfinite(v[n]).all() for n in ("exp_avg", "exp_avg_sq")
            ):
                raise ValueError("incomplete Adam endpoint")
        atomic_save(state, d / "endpoint.pth")
        export(model.eval(), d)
        receipt([d / "endpoint.pth", d / "diagnostic.onnx", d / "report.json"], d / "complete.json")
        markers.append(d / "complete.json")
    receipt(markers, root / f"train-{seed}.json")


def freeze(root, c):
    graphs = dict(c["controls"])
    files = [root / n for n in ("prepared.json", "pairs.json", "preflight-complete.json")]
    for seed in c["schedules"]:
        files.append(root / f"train-{seed}.json")
        for arm, origin in itertools.product(ARMS, c["origins"]):
            label = f"{seed}/{arm}/{origin}"
            d = root / "training" / label
            files.append(d / "complete.json")
            graphs[label] = str(d / "diagnostic.onnx")
    for p in files:
        checked_receipt(p)
    verify({p: c["hashes"][p] for p in c["controls"].values()})
    registered(
        dict(models=graphs, hashes={p: sha256_file(Path(p)) for p in graphs.values()}),
        root / "frozen.json",
    )
    receipt([*files, root / "frozen.json"], root / "freeze-complete.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "pairs", "preflight", "train", "freeze"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prior", type=Path)
    p.add_argument("--seed", choices=("851", "852"))
    args = p.parse_args()
    root = args.output.resolve()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        if not args.prior:
            p.error("prepare requires --prior")
        root.mkdir(parents=True, exist_ok=False)
    tag = args.mode + ("-" + args.seed if args.seed else "")
    with (root / (tag + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.mode == "prepare":
                return prepare(root, args.prior.resolve())
            checked_receipt(root / "prepared.json")
            c = read(root / "registration.json")
            if list(map(str, catalogs(Path(c["repository"])))) != c["evaluation_catalogs"]:
                raise ValueError("source reservations changed")
            verify(c["hashes"])
            for copy in (root / "source/training").rglob("*.py"):
                if (
                    sha256_file(
                        Path(c["repository"])
                        / "training"
                        / copy.relative_to(root / "source/training")
                    )
                    != c["hashes"][str(copy)]
                ):
                    raise ValueError(f"registered source drift: {copy}")
            if args.mode == "train":
                if not args.seed:
                    p.error("train requires --seed")
                for name in ("pairs", "preflight-complete"):
                    checked_receipt(root / (name + ".json"))
                train(root, c, args.seed)
            else:
                {"preflight": preflight, "pairs": prepare_pairs, "freeze": freeze}[args.mode](
                    root, c
                )
        except BaseException:
            registered({"traceback": traceback.format_exc()}, root / (tag + "-failure.json"))
            raise


if __name__ == "__main__":
    main()
