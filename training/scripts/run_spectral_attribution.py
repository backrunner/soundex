"""P86 finite optimizer attribution on the original P85 TRAIN schedules."""

import argparse
import itertools
import traceback
from pathlib import Path

import torch

from data.broad_coverage import BoundedEnvelopeClips
from data.causal_study import load_sources
from evaluation.adapter_runtime import export
from evaluation.reporting import sha256_file
from evaluation.spectral_update_attribution import TERMS, finite_step, gradient_geometry, gradients
from evaluation.trainability_audit import assert_reserved_isolation
from models.fused_spectrum import phase_objective
from models.restoration_head import predict_budget
from scripts.audit_fused_spectrum import snapshot
from scripts.audit_phase_routing import continued, exact
from scripts.run_anchored_pilot import verify
from scripts.run_band_capacity_training import update
from scripts.run_band_training import isolated_rows, jsonl
from scripts.run_consistency_followup import read, registered
from scripts.run_continuation_factorial import batch_pool
from scripts.run_longform_review import checked_receipt, receipt
from scripts.summarize_guarded_transfer import coverage


def select_transfer(banks, allowed, rows):
    seen = set()
    music = []
    for bank in banks.values():
        for draw in bank["fresh"][4:16]:
            for spec in draw:
                row = rows[spec["row_id"]]
                source = row["source_checksum"]
                if (
                    row["corpus"] == "music_library"
                    and spec["row_id"] in allowed
                    and source not in seen
                ):
                    music.append(spec)
                    seen.add(source)
    if len(music) < 20:
        raise ValueError("insufficient recording-disjoint TRAIN music")
    return [music[i : i + 5] for i in range(0, 20, 5)]


def catalogs(repo):
    return sorted(
        p
        for folder in ("runs", "archive/runs")
        for p in (repo / "data" / folder).glob("*/evaluation-catalog.jsonl")
    )


def prepare(root, prior):
    repo = Path(__file__).resolve().parents[2]
    checked_receipt(prior / "prepare-complete.json")
    checked_receipt(prior / "freeze-complete.json")
    c = read(prior / "registration.json")
    rows, manifests = load_sources(list(map(Path, c["manifests"])))
    fit = {
        seed + "/" + arm: groups[:4]
        for seed, bank in c["schedules"].items()
        for arm, groups in bank.items()
    }
    fit_rows = [rows[s["row_id"]] for groups in fit.values() for g in groups for s in g]
    cat = repo / "data/catalogs/current-approved.jsonl"
    reservations = catalogs(repo)
    reserved = [r for f in reservations for r in jsonl(f)]
    universe = list(rows.values()) + jsonl(cat) + reserved
    assert_reserved_isolation(fit_rows, universe, reserved)
    allowed = isolated_rows(
        rows, {r["track_id"] for r in rows.values()}, universe, reserved + fit_rows
    )
    transfer = select_transfer(c["schedules"], allowed, rows)
    reviewed = [rows[s["row_id"]] for group in transfer for s in group]
    assert_reserved_isolation(reviewed, universe, reserved + fit_rows)
    # All rows belong to the exact P85 training banks, previously screened against
    # short development and review sources in addition to evaluation catalogs.
    used = {r["row_id"]: r for r in fit_rows + reviewed}
    frozen = read(prior / "frozen.json")
    history = {}
    hashes = {
        p: c["hashes"][p]
        for p in (str(cat), *manifests, c["detector"], c["binary"], *c["control_graphs"].values())
    }
    for e in c["origins"].values():
        hashes[e["path"]] = e["sha256"]
    for seed, arm, origin in itertools.product(c["schedules"], ("fresh", "repeat"), c["origins"]):
        name = f"{seed}/{arm}/{origin}"
        p = prior / "training" / name / "endpoint.pth"
        hashes[str(p)] = frozen["hashes"][str(p)]
        history[name] = str(p)
    for row in used.values():
        for key in ("degraded", "clean"):
            hashes[str(Path(row["_root"]) / row[key + "_path"])] = row[key + "_checksum"]
    snapshot(root)
    for p in (
        prior / "registration.json",
        prior / "frozen.json",
        *reservations,
        *(p for p in (root / "source").rglob("*") if p.is_file()),
    ):
        hashes[str(p)] = sha256_file(p)
    verify(hashes)
    exposure = {}
    for name, groups in {**fit, "transfer": transfer}.items():
        samples = [{"spec": s, "row": rows[s["row_id"]]} for g in groups for s in g]
        exposure[name] = coverage([{"samples": {"train": samples}}], "train")
    registered(
        {
            "prior": str(prior),
            "origins": c["origins"],
            "controls": c["control_graphs"],
            "binary": c["binary"],
            "detector": c["detector"],
            "catalogs": list(map(str, reservations)),
            "repository": str(repo),
            "history": history,
            "hashes": hashes,
            "rows": used,
            "fit": fit,
            "transfer": transfer,
            "coverage": exposure,
            "native_draws": [0, 1],
            "hypothesis": "Does a particular stage/role of the first canonical P85 update consistently lower realized HF power on other TRAIN recordings where the parent underpredicts it? P39/P40/P75 do not measure this conditional intervention in these parents and schedules.",
            "optimizer": "Replay P85 step one for both exposure arms, schedules and magnitude seeds. Check exact historical step telemetry, verify canonical model and both moments bitwise against a separately materialized full gradient. Subtract each isolated half-role log-risk gradient from that same full preclip gradient, recompute global clip and take one identical persistent Adam step. Zero new gradient with persistent moments is the history-only control. Marginals need not sum. No coefficients fitted.",
            "measurement": "Freeze all interventions before transfer. Fit retains 4 music/1 speech per draw. Transfer draws 0-3 each have five distinct music recordings, disjoint by connected work from all fit cells. Direct FFT256 and raw OLA on all 4, Rust on 0-1 with a paired and identity trace in draw 0. Match untreated, parent, identity DSP and historical legacy. Actual full minus omission measures conditional inclusion; full minus history measures current-batch effect. Use original-reference HF signed prediction-minus-reference power with absolute deficit, magnitude convergence, shape, absolute error, dynamics and PCM. Separate paired/identity. No speaker-disjoint speech transfer is available after development reservations. Retain all cases, reference powers and low-energy counterexamples, strict source bootstrap 2000/71. No loss change, acceptance gate, blind listening or qualification.",
        },
        root / "registration.json",
    )
    receipt([root / "registration.json"], root / "prepared.json")


def materialize(root, c, name, groups):
    subset = {s["row_id"]: c["rows"][s["row_id"]] for g in groups for s in g}
    clips = BoundedEnvelopeClips(subset, Path(c["detector"]), root / "cache" / name, capacity=80)
    return batch_pool(groups, clips)


def save_endpoint(root, name, model, optimizer, stats):
    directory = root / "endpoints" / name
    directory.mkdir(parents=True, exist_ok=False)
    state = directory / "state.pth"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, state)
    export(model, directory)
    registered(stats, directory / "step.json")
    return {"state": str(state), "graph": str(directory / "diagnostic.onnx")}


def train(root, c):
    endpoints = {}
    for name, groups in c["fit"].items():
        items = materialize(root, c, name, groups)
        for origin, e in c["origins"].items():
            prefix = name + "/" + origin
            saved = torch.load(e["path"], map_location="cpu", weights_only=False)
            model, opt = continued(saved)
            parts, risks = gradients(model, items)
            for obj, ctx in items:
                prediction, _ = predict_budget(model, obj.batch, ctx)
                cost = phase_objective(prediction, obj.batch, include_fused=True)
                (cost / len(items)).backward()
            full = torch.cat([p.grad.detach().flatten() for p in model.parameters()])
            geometry = gradient_geometry(parts, full)
            if geometry["sum_residual_relative_l2"] > 1e-4:
                raise ValueError("stage/role derivatives do not reconstruct the canonical gradient")
            model, opt = continued(saved)
            canonical = update(model, items, opt)
            old = torch.load(c["history"][prefix], weights_only=False, map_location="cpu")
            exact(canonical, old["steps"][0])
            duplicate, other = continued(saved)
            finite_step(duplicate, other, full, canonical["objective_before"])
            exact(model.state_dict(), duplicate.state_dict())
            exact(opt.state_dict(), other.state_dict())
            endpoints[prefix + "/full"] = save_endpoint(
                root, prefix + "/full", model, opt, canonical
            )
            registered({"risks": risks, **geometry}, root / "gradients" / (prefix + ".json"))
            for key in ("history", *TERMS):
                label = "history/" + origin if key == "history" else prefix + "/omit_" + key
                if label in endpoints:
                    continue
                model, opt = continued(saved)
                vector = torch.zeros_like(full) if key == "history" else full - parts[key]
                risk = 0.0 if key == "history" else canonical["objective_before"] - risks[key]
                stats = finite_step(model, opt, vector, risk)
                endpoints[label] = save_endpoint(root, label, model, opt, stats)
            print("frozen", prefix, flush=True)
    if len(endpoints) != 58:
        raise ValueError("incomplete one-step factorial")
    paths = [Path(path) for entry in endpoints.values() for path in entry.values()]
    registered(
        {"endpoints": endpoints, "hashes": {str(p): sha256_file(p) for p in paths}},
        root / "frozen.json",
    )
    receipt([root / "frozen.json"], root / "freeze-complete.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "train", "review"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior", type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        if not args.prior:
            parser.error("prepare requires --prior")
        root.mkdir(parents=True, exist_ok=False)
    with (root / (args.mode + ".started")).open("x") as stream:
        stream.write(args.mode)
    try:
        if args.mode == "prepare":
            prepare(root, args.prior.resolve())
        else:
            checked_receipt(root / "prepared.json")
            c = read(root / "registration.json")
            if list(map(str, catalogs(Path(c["repository"])))) != c["catalogs"]:
                raise ValueError("source reservation changed since registration")
            verify(c["hashes"])
            if args.mode == "train":
                train(root, c)
            else:
                from scripts.review_spectral_attribution import review

                checked_receipt(root / "freeze-complete.json")
                review(root, c)
    except BaseException:
        registered({"traceback": traceback.format_exc()}, root / (args.mode + "-failure.json"))
        raise


if __name__ == "__main__":
    main()
