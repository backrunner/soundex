"""P90 matched TRAIN continuations with fixed full-static HF supervision."""

import argparse
import fcntl
import itertools
import traceback
from pathlib import Path
from statistics import mean

import torch

from data.causal_study import load_sources
from evaluation.longform_review import aliases, history_files
from evaluation.reporting import sha256_file
from evaluation.spectral_training import adam_update
from evaluation.trainability_audit import assert_reserved_isolation
from models.fused_spectrum import BURN, phase_objective
from models.hf_level_change import hf_change_risks
from models.raw_hf_shape import hf_shape_risk
from models.restoration_head import predict_budget
from scripts.audit_fused_spectrum import snapshot
from scripts.audit_phase_routing import exact
from scripts.run_anchored_pilot import verify
from scripts.run_band_training import jsonl
from scripts.run_consistency_followup import read, registered
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import WEIGHT, closure, native_raw, shape_update
from scripts.run_spectral_attribution import catalogs
from scripts.run_temporal_hf_shape import preflight, train

ARMS = ("level", "bins", "static")
EXTRA = 0.0625


def prepare(root, prior):
    checked_receipt(prior / "prepared.json")
    checked_receipt(prior / "freeze-complete.json")
    checked_receipt(prior / "complete.json")
    old = read(prior / "registration.json")
    repo = Path(old["repository"])
    p88 = Path(old["prior"])
    rows, manifests = load_sources(list(map(Path, old["manifests"])))
    histories = history_files(repo / "data")
    inventory = sorted(set(histories) | set((repo / "data/catalogs").glob("*.jsonl")))
    universe = {frozenset(aliases(r)): r for p in inventory for r in jsonl(p)}
    keys = {
        s: {d["row_id"] for group in bank for d in group} for s, bank in old["schedules"].items()
    }
    used = [rows[k] for k in set.union(*keys.values())]
    reserved = [r for p in catalogs(repo) for r in jsonl(p)]
    assert_reserved_isolation(used, list(universe.values()), reserved)
    support = {
        s: closure({a for k in ids for a in aliases(rows[k])}, universe) for s, ids in keys.items()
    }
    hashes = {**manifests, **{str(p): sha256_file(p) for p in inventory}}
    for r in used:
        for role in ("clean", "degraded"):
            hashes[str(Path(r["_root"]) / r[role + "_path"])] = r[role + "_checksum"]
    probes = []
    for seed, bank in old["schedules"].items():
        for i in [*range(4), *range(len(bank) - 4, len(bank))]:
            for j, spec in enumerate(bank[i]):
                r = rows[spec["row_id"]]
                probes.append(
                    dict(
                        id=f"{seed}-{i:03d}-{j}",
                        seed=seed,
                        group=i,
                        slot=j,
                        spec=spec,
                        source=r["source_checksum"],
                        corpus=r["corpus"],
                        codec=r["codec_id"],
                        view=r["channel_role"],
                        rate=r["sample_rate"],
                        other_unexposed=not bool(
                            aliases(r) & support[next(s for s in keys if s != seed)]
                        ),
                    )
                )
    assets = read(prior / "frozen.json")
    graphs = {
        k: v
        for k, v in assets["models"].items()
        if "/" not in k or "/shape/" in k or "/control/" in k
    }
    hashes.update({p: assets["hashes"][p] for p in graphs.values()})
    for p in [old["binary"], old["detector"], *(v["path"] for v in old["origins"].values())]:
        hashes[p] = old["hashes"][p]
    for tag in ["preflight-complete", "train-851", "train-852"]:
        checked_receipt(p88 / (tag + ".json"))
        hashes.update(read(p88 / (tag + ".json"))["files"])
    for seed, origin in itertools.product(keys, old["origins"]):
        for arm in ("control", "shape"):
            m = p88 / "training" / seed / arm / origin / "complete.json"
            checked_receipt(m)
            hashes.update(read(m)["files"])
    checked_receipt(prior / "pairs.json")
    aac = [r for r in read(prior / "cases.json") if r["codec"] == "aac-lc-cbr-96"]
    if len(aac) != 16 or len({r["source"] for r in aac}) != 16:
        raise ValueError("complete P89 AAC recheck required")
    pairs = read(prior / "pairs.json")["files"]
    for case in aac:
        for field in ("input", "ref"):
            hashes[case[field]] = pairs[case[field]]
    snapshot(root)
    extra = [
        prior / "registration.json",
        prior / "frozen.json",
        p88 / "registration.json",
        repo / "docs/studies/temporal-hf-shape-p89.md",
        repo / "docs/evaluation-protocol.md",
        *(p for p in (root / "source").rglob("*") if p.is_file()),
    ]
    hashes.update({str(p): sha256_file(p) for p in extra})
    verify(hashes)
    c = {
        k: old[k]
        for k in (
            "repository",
            "manifests",
            "schedules",
            "origins",
            "detector",
            "binary",
            "control_graphs",
            "coverage",
        )
    }
    c.update(
        version="soundex-p90-level-change-v1",
        prior=str(p88),
        p89=str(prior),
        controls=graphs,
        hashes=hashes,
        evaluation_catalogs=list(map(str, catalogs(repo))),
        probes=probes,
        aac=aac,
        weights={"static": 0.5 * WEIGHT, "extra": EXTRA},
        budget="Two P74 parents x both 32-step P85 schedules x full static, full static + HF signed level change or full static + HF signed bin change. Persistent Adam, same four 4:1 paired music/speech batches per update and parallel clean inputs. Reproduce each P88 static model, Adam state and history exactly before comparisons.",
        hypothesis="P89 temporal-shape improved shape-change power while hurting level-change power. Hold the full 0.125 P88 static coefficient fixed. Add 0.0625 on paired raw PCM for either signed scalar HF RMS norm changes or P32 signed magnitude-bin changes restricted to exactly the same HF band. Shared clean denominator and smooth RMS. Original joint still includes its usual direct, raw and fused losses and historical multiband dynamics.",
        review="Freeze all endpoints. Use all 80 paired first/last TRAIN slots and their clean roles. Report own fit and other schedule's subset disjoint by connected work aliases from this continuation. Both are TRAIN, and earlier parents may have seen them. For each report original reference, strict v2 raw and native, matched arms, P88 joint, parent, untreated and identity DSP. Equal recording weights, 2000 bootstrap draws seed 71. All sixteen P89 AAC conditions are retrospective stereo rechecks, independent from the TRAIN screen. No new evaluation works.",
        gate="Advance to a new-source study only if every level-minus-static cell has lower native calibrated HF level dynamics RMS, lower positive-rise and negative-fall envelope errors and no higher HF static shape or within-band shape-change power on both own fit and cross-schedule TRAIN recording means. All five must be defined. Show level versus equal-weight bin dynamics and all adverse cases, alongside raw, normal Rust output, clean, AAC, legacy, untreated and identity DSP. No intermediate selection, threshold search or claim about audibility.",
    )
    registered(c, root / "registration.json")
    receipt([root / "registration.json"], root / "prepared.json")


def terms(model, obj, ctx, features):
    b = obj.batch
    pred, _ = predict_budget(model, b, ctx)
    base = phase_objective(pred, b, include_fused=True)
    paired = ~b["identity"].bool()
    raw = native_raw(model, b, ctx, paired, features)
    target = b["clean_wave"][paired, BURN * 128 : -128]
    rates = b["rate"][paired]
    level, bins = hf_change_risks(raw, target, rates)
    return base, hf_shape_risk(raw, target, rates).mean(), level.mean(), bins.mean()


def update(model, opt, arm, batches, features):
    if arm == "static":
        return shape_update(model, batches, opt, features)
    history = []

    def backward():
        for (obj, ctx), x in zip(batches, features, strict=True):
            base, static, level, bins = terms(model, obj, ctx, x)
            extra = {"level": level, "bins": bins}[arm]
            risk = base + 0.5 * WEIGHT * static + EXTRA * extra
            (risk / len(batches)).backward()
            history.append([float(v.detach()) for v in (base, static, level, bins, risk)])
        return mean(row[-1] for row in history)

    step = adam_update(model.parameters(), opt, backward)
    return {
        **step,
        **dict(
            zip(
                ("common", "static", "level", "bins", "risk"),
                map(mean, zip(*history, strict=True)),
                strict=True,
            )
        ),
    }


def freeze(root, c):
    files = [root / "prepared.json", root / "preflight-complete.json"]
    graphs = dict(c["controls"])
    for seed in c["schedules"]:
        files.append(root / f"train-{seed}.json")
        for arm, origin in itertools.product(ARMS, c["origins"]):
            d = root / "training" / seed / arm / origin
            files.append(d / "complete.json")
            if arm == "static":
                previous = Path(c["prior"]) / "training" / seed / "shape" / origin
                a, b = (
                    torch.load(x / "endpoint.pth", map_location="cpu", weights_only=False)
                    for x in (d, previous)
                )
                for key in ("model", "optimizer"):
                    exact(a[key], b[key])
                if a["steps"] != b["steps"] or sha256_file(d / "diagnostic.onnx") != sha256_file(
                    previous / "diagnostic.onnx"
                ):
                    raise ValueError("P88 control history or export differs")
            else:
                graphs[f"{seed}/{arm}/{origin}"] = str(d / "diagnostic.onnx")
    for p in files:
        checked_receipt(p)
    registered(
        dict(
            models=graphs,
            hashes={p: sha256_file(Path(p)) for p in graphs.values()},
            static_reproductions=4,
        ),
        root / "frozen.json",
    )
    receipt([*files, root / "frozen.json"], root / "freeze-complete.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "preflight", "train", "freeze"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--seed", choices=("851", "852"))
    a = parser.parse_args()
    root = a.output.resolve()
    torch.set_num_threads(1)
    if a.mode == "prepare":
        if not a.prior:
            parser.error("prepare requires --prior")
        root.mkdir(parents=True, exist_ok=False)
    if a.mode == "train" and not a.seed:
        parser.error("train requires --seed")
    tag = a.mode + ("-" + a.seed if a.seed else "")
    with (root / (tag + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if a.mode == "prepare":
                return prepare(root, a.prior.resolve())
            checked_receipt(root / "prepared.json")
            c = read(root / "registration.json")
            verify(c["hashes"])
            if list(map(str, catalogs(Path(c["repository"])))) != c["evaluation_catalogs"]:
                raise ValueError("evaluation reservations changed")
            for p in (root / "source/training").rglob("*.py"):
                if (
                    sha256_file(
                        Path(__file__).resolve().parents[1]
                        / p.relative_to(root / "source/training")
                    )
                    != c["hashes"][str(p)]
                ):
                    raise ValueError(f"registered implementation drift: {p}")
            if a.mode == "preflight":
                preflight(root, c, hf_change_risks)
            elif a.mode == "train":
                checked_receipt(root / "preflight-complete.json")
                train(root, c, a.seed, arms=ARMS, updater=update)
            else:
                freeze(root, c)
        except BaseException:
            registered({"traceback": traceback.format_exc()}, root / (tag + "-failure.json"))
            raise


if __name__ == "__main__":
    main()
