"""P84 controlled continuation at two phase-readout gains and two crop schedules.

SPDX-License-Identifier: Apache-2.0
"""

import argparse
import itertools
import random
import traceback
from collections import defaultdict
from pathlib import Path

import torch

from data.broad_coverage import BoundedEnvelopeClips, LazyPool, allowed_starts, protected_intervals
from data.causal_study import SAMPLES, load_sources, source_origin
from evaluation.adapter_runtime import export
from evaluation.phase_routed_update import update
from evaluation.phase_update_coordinates import canonical_model_state, continued, stepper
from evaluation.realized_relation_updates import STEPS, draws_for_step, scores_v2
from evaluation.reporting import sha256_file, write_json_report
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.trainability_audit import assert_reserved_isolation
from models.direct_spectrum_objective import direct_spectrum_loss
from models.fused_spectrum import BURN, fused_spectrum_loss, fused_stages, prepare_fusion
from models.multires_spectrum import multires_spectrum_loss, supervised_waves
from models.restoration_head import predict_budget
from scripts.audit_fused_spectrum import snapshot
from scripts.audit_phase_routing import add_records, exact, native, samples
from scripts.run_anchored_pilot import verify
from scripts.run_band_training import assert_catalogs_unchanged, jsonl
from scripts.run_consistency_followup import read, registered
from scripts.run_phase_temporal_training import fresh
from scripts.run_realized_relation_updates import TRACE_ROLES, frozen_native
from scripts.summarize_guarded_transfer import coverage

ARMS = {
    "repeat1": (1, "repeat"),
    "repeat64": (64, "repeat"),
    "fresh1": (1, "fresh"),
    "fresh64": (64, "fresh"),
}
CONTRASTS = (
    ("fresh1", "repeat1"),
    ("fresh64", "repeat64"),
    ("repeat64", "repeat1"),
    ("fresh64", "fresh1"),
)
MATCH = ("source_checksum", "track_id", "corpus", "codec_id", "sample_rate", "channel_role")


def paired_schedules(schedule, rows, fit):
    order = [d for step in range(STEPS) for d in draws_for_step(fit, step)]
    return matched_windows(schedule, rows, order, seed=84)


def matched_windows(schedule, rows, order, *, seed):
    # Match physical source time across manifest rows that may overlap.
    base = {d: [s["spec"] for s in samples(schedule, rows, d)] for d in dict.fromkeys(order)}
    occupied = protected_intervals([s for specs in base.values() for s in specs], rows)
    previous = defaultdict(list)
    matches = defaultdict(list)
    for row in sorted(rows.values(), key=lambda r: r["row_id"]):
        if row["split"] == "train" and not row["held_out"]:
            matches[tuple(row[k] for k in MATCH)].append(row)
    rng = random.Random(seed)
    banks = {"fresh": [], "repeat": []}
    for draw in order:
        banks["repeat"].append(base[draw])
        new = []
        for spec in base[draw]:
            original = rows[spec["row_id"]]
            choices = []
            source = original["source_checksum"]
            for row in matches[tuple(original[k] for k in MATCH)]:
                for lo, hi in allowed_starts(row, occupied):
                    # Endpoints and hop-spaced interior candidates, independent of audio.
                    starts = sorted({lo, hi, *range(lo, hi + 1, 128)})
                    for start in starts:
                        position = source_origin(row) + start
                        distance = min(
                            (abs(position - v) for v in previous[source]), default=SAMPLES
                        )
                        if distance:
                            choices.append((min(SAMPLES, distance), row["row_id"], start, position))
            if not choices:
                raise ValueError(f"insufficient distinct training positions for {spec}")
            best = max(c[0] for c in choices)
            _, row_id, start, position = rng.choice([c for c in choices if c[0] == best])
            previous[source].append(position)
            moved = {**spec, "row_id": row_id, "start": start}
            new.append(moved)
        banks["fresh"].append(new)
    return banks


def prepare(prior, root):
    snapshot(root)
    plan = read(prior / "registration.json")
    parent = read(Path(plan["p74"]) / "registration.json")
    historic = read(prior / "complete.json")["files"]
    schedule = read(Path(parent["schedule"]))["optimization"]
    rows, inputs = load_sources(list(map(Path, parent["manifests"])))
    banks = paired_schedules(schedule, rows, plan["fit"])
    repo = Path(parent["repository"])
    catalogs = sorted((repo / "data/runs").glob("*/evaluation-catalog.jsonl"))
    assert_catalogs_unchanged(catalogs, plan["evaluation_catalogs"])
    catalog = repo / "data/catalogs/current-approved.jsonl"
    review = read(Path(parent["review_schedule"]))
    reserved = [r for p in catalogs for r in jsonl(p)]
    reserved += [rows[review["specs"][i]["row_id"]] for d in review["review"] for i in d]
    test = [s["row"] for d in plan["transfer"] for s in samples(schedule, rows, d)]
    universe = list(rows.values()) + jsonl(catalog)
    assert_reserved_isolation(test, universe, reserved)
    counts = {}
    for label, bank in banks.items():
        selected = [{"spec": spec, "row": rows[spec["row_id"]]} for draw in bank for spec in draw]
        assert_reserved_isolation([s["row"] for s in selected], universe, reserved + test)
        counts[label] = coverage([{"samples": {"train": selected}}], "train")
    files = [
        *inputs,
        *map(str, catalogs),
        str(catalog),
        parent["schedule"],
        parent["review_schedule"],
        parent["binary"],
        parent["detector"],
        str(Path(plan["p74"]) / "registration.json"),
        *(e["path"] for e in plan["endpoints"].values()),
    ]
    hashes = {p: plan["hashes"][p] for p in files}
    for filename in ("registration.json", "frozen.json", "records.json", "native-graphs.json"):
        p = str(prior / filename)
        hashes[p] = historic[p]
    old = read(prior / "frozen.json")["endpoints"]
    for origin in plan["endpoints"]:
        for path in (
            old[origin + "/old"]["path"],
            str(prior / "exports" / origin / "old/diagnostic.onnx"),
        ):
            hashes[path] = historic[path]
    for dr in plan["native_draws"]:
        for draws in plan["native_controls"].values():
            for output in draws[str(dr)]:
                for p in (Path(output), Path(output).with_name("input.sxa")):
                    hashes[str(p)] = plan["hashes"][str(p)]
        for origin in plan["endpoints"]:
            for i, filename in itertools.product(range(10), ("input.sxa", "output.sxa")):
                p = str(prior / "native" / origin / "old" / str(dr) / str(i) / filename)
                hashes[p] = historic[p]
    for p in (root / "source").rglob("*"):
        if p.is_file():
            hashes[str(p)] = sha256_file(p)
    protocol = repo / "docs/evaluation-protocol.md"
    hashes[str(protocol)] = plan["hashes"][str(protocol)]
    verify(hashes)
    # Keep original draw IDs for exact comparison with frozen per-case scores.
    panel = {
        str(d): [s["spec"] for s in samples(schedule, rows, d)]
        for d in plan["fit"] + plan["transfer"]
    }
    registered(
        {
            "format": "soundex-continuation-factorial-p84-v1",
            "prior": str(prior),
            "hypothesis": "P83 old continuation improves repeated fit but has adverse transfer means. Isolate crop repetition, physical last-layer step and their interaction at fixed exposure count.",
            "fit": plan["fit"],
            "transfer": plan["transfer"],
            "native_draws": plan["native_draws"],
            "panel": panel,
            "schedules": banks,
            "coverage": counts,
            "hashes": hashes,
            "arms": ARMS,
            "origins": plan["endpoints"],
            "steps": STEPS,
            "design": "16 steps x 4 draws x 5 paired+5 identity roles, all four P74 origins. Old joint objective, copied Adam, gain1/64 in equivalent coordinates. Each fresh window including warmup excludes the whole original bank and has distinct physical start. Maximize distance to prior fresh starts up to one window. Short sources may overlap among fresh windows. Report union duration. Historically exposed parents.",
            "analysis": "Freeze every endpoint/graph before scoring. Primary native paired music on fixed transfer: fresh minus repeated at both gains, gain64 minus gain1 on both schedules, and difference of exposure effects (64 minus 1). Paired recording bootstrap 2000 seed71. Report all origins; corroboration means coherent direction across origins and interval support, mixed evidence remains unresolved. No winner selection. Fixed fit, raw/proxy/native and direct component rulers, speech/identity and all counterexamples retained. Compare each cell with parent, native untreated and identity DSP. No full-training, test, listening or runtime qualification.",
        },
        root / "registration.json",
    )


def batch_pool(draws, clips):
    specs = [s for d in draws for s in d]
    pool = LazyPool(specs, clips)
    return [pool.select(range(i, i + 5)) for i in range(0, len(specs), 5)]


def train(config, banks, old, root):
    endpoints, graphs = {}, {}
    for origin, entry in config["origins"].items():
        saved = torch.load(entry["path"], weights_only=False, map_location="cpu")
        for label, (gain, exposure) in ARMS.items():
            model, optimizer = continued(saved, gain)
            steps = []
            for step in range(STEPS):
                group = banks[exposure][4 * step : 4 * step + 4]
                steps.append(update(model, group, optimizer, "old", adam_step=stepper(model)))
            result = {
                "model": canonical_model_state(model),
                "coordinate_model": model.state_dict(),
                "coordinate_optimizer": optimizer.state_dict(),
                "kind": saved["kind"],
                "seed": saved["seed"],
                "steps": steps,
                "arm": label,
                "parent": entry,
            }
            if label == "repeat64":
                expected = torch.load(
                    old[origin + "/old"]["path"], weights_only=False, map_location="cpu"
                )
                for key in ("model", "coordinate_model", "coordinate_optimizer"):
                    exact(result[key], expected[key])
            name = origin + "/" + label
            path = root / "endpoints" / name / "endpoint.pth"
            path.parent.mkdir(parents=True)
            torch.save(result, path)
            endpoints[name] = {"path": str(path), "sha256": sha256_file(path)}
            canonical = fresh(saved["kind"], saved["seed"]).eval()
            canonical.load_state_dict(result["model"])
            export(canonical, root / "exports" / name)
            graph = root / "exports" / name / "diagnostic.onnx"
            graphs[str(graph)] = sha256_file(graph)
            if label == "repeat64":
                verify(
                    {
                        str(graph): config["hashes"][
                            str(Path(config["prior"]) / "exports" / origin / "old/diagnostic.onnx")
                        ]
                    }
                )
            print("endpoint", name, flush=True)
    registered({"endpoints": endpoints, "graphs": graphs}, root / "frozen.json")


def evaluation_schedule(config):
    specs, draws = [], [[] for _ in range(max(map(int, config["panel"])) + 1)]
    for draw, group in config["panel"].items():
        draws[int(draw)] = list(range(len(specs), len(specs) + len(group)))
        specs.extend(group)
    return {"specs": specs, "draws": draws}


@torch.no_grad()
def evaluate(config, root, clips, parent, rows):
    prior = Path(config["prior"])
    previous = read(prior / "registration.json")
    history = {(r["path"], r["case"]): r for r in read(prior / "records.json")}
    schedule = evaluation_schedule(config)
    items = dict(
        zip(map(int, config["panel"]), batch_pool(config["panel"].values(), clips), strict=True)
    )
    records = []

    def save(draw, name, scores):
        add_records(records, config, schedule, rows, draw, name, scores)

    def old_scores(draw, name):
        result = []
        for role, s in enumerate(samples(schedule, rows, draw) * 2):
            record = history[name, f"{draw}/{role}"]
            if s != record["sample"]:
                raise ValueError("P83 case source or spec changed")
            result.append(record["scores"])
        return result

    frozen = read(root / "frozen.json")
    models = {**frozen["endpoints"], **{k + "/parent": v for k, v in config["origins"].items()}}
    for name, entry in models.items():
        saved = torch.load(entry["path"], weights_only=False, map_location="cpu")
        model = fresh(saved["kind"], saved["seed"]).eval()
        model.load_state_dict(saved["model"])
        origin, arm = name.split("/")
        for draw, (objective, context) in items.items():
            batch = objective.batch
            prediction, _ = predict_budget(model, batch, context)
            direct = direct_spectrum_loss(prediction, batch)
            values = {
                **direct["components"],
                "common_risk": sum(
                    x["per_example"].log1p()
                    for x in (
                        direct,
                        multires_spectrum_loss(prediction, batch),
                        fused_spectrum_loss(prediction, batch),
                    )
                ),
            }
            save(
                draw,
                "direct/" + name,
                [{k: float(v[i]) for k, v in values.items()} for i in range(len(prediction))],
            )
            raw, ref = supervised_waves(prediction, batch)
            region = slice(BURN * 128, batch["pcm"].shape[-1] - 128)
            fused = fused_stages(prediction, batch["x"], prepare_fusion(batch))["final"][:, region]
            for route, wave in (("raw", raw), ("proxy", fused)):
                metrics = scores_v2(wave, ref, batch["rate"])
                if arm in ("repeat64", "parent") and metrics != old_scores(
                    draw, route + "/" + origin + ("/old" if arm == "repeat64" else "/parent")
                ):
                    raise ValueError("P83 historical wave scores changed")
                save(draw, route + "/" + name, metrics)
            if draw not in config["native_draws"]:
                continue
            if arm in ("repeat64", "parent"):
                label = origin + ("/old" if arm == "repeat64" else "/parent")
                if arm == "parent":
                    paths = previous["native_controls"][label][str(draw)]
                else:
                    paths = [
                        str(prior / "native" / label / str(draw) / str(i) / "output.sxa")
                        for i in range(len(prediction))
                    ]
                # Bind exact input and rate, then recompute all scores from frozen PCM.
                wave = frozen_native(paths, batch)
                metrics = scores_v2(wave[:, region], ref, batch["rate"])
                if metrics != old_scores(draw, "native/" + label):
                    raise ValueError("reused native comparison changed")
            else:
                wave, check = native(
                    Path(parent["binary"]),
                    root / "exports" / name / "diagnostic.onnx",
                    batch,
                    root / "native" / name / str(draw),
                    True,
                    trace_roles=TRACE_ROLES,
                )
                registered(check, root / "checks" / name / f"{draw}.json")
                if not check["passed"]:
                    raise ValueError("native trace correspondence failed")
                metrics = scores_v2(wave[:, region], ref, batch["rate"])
            save(draw, "native/" + name, metrics)
        print("scored", name, flush=True)
    for draw, (objective, _) in items.items():
        batch = objective.batch
        region = slice(BURN * 128, batch["pcm"].shape[-1] - 128)
        controls = {"untreated": batch["dry"]}
        if draw in config["native_draws"]:
            controls["native/identity_dsp"] = frozen_native(
                previous["native_controls"]["identity_dsp"][str(draw)], batch
            )
        for name, wave in controls.items():
            metrics = scores_v2(wave[:, region], batch["clean_wave"][:, region], batch["rate"])
            if metrics != old_scores(draw, name):
                raise ValueError("untreated or identity DSP scores changed")
            save(draw, name, metrics)
    registered(records, root / "records.json")
    return records


def effects(records, fresh_arm, repeated_arm, name):
    # Paired case differences feed the same recording-cluster bootstrap for interaction.
    base = {(r["source"], r["case"]): r["scores"] for r in records if r["path"] == repeated_arm}
    result = []
    for r in records:
        if r["path"] == fresh_arm:
            scores = base.pop((r["source"], r["case"]))
            if r["scores"].keys() != scores.keys():
                raise ValueError("factorial cell metric schema differs")
            delta = {
                k: (v - scores[k] if v is not None and scores[k] is not None else None)
                for k, v in r["scores"].items()
            }
            result.append({**r, "path": name, "scores": delta})
    if base or not result:
        raise ValueError("incomplete factorial pairs")
    return result


def assess(records, config, root):
    for pop, role, corpus in itertools.product(
        ("fit", "transfer"), ("paired", "identity"), ("music_library", "speech_library", "all")
    ):
        selected = [
            r
            for r in records
            if r["population"] == pop
            and r["role"] == role
            and (corpus == "all" or r["corpus"] == corpus)
        ]
        for origin, route in itertools.product(
            config["origins"], ("direct", "raw", "proxy", "native")
        ):
            rows = [r for r in selected if route != "native" or r["draw"] in config["native_draws"]]
            prefix = f"{route}/{origin}/"
            pairs = [
                (prefix + a, prefix + b) for a, b in (*CONTRASTS, *[(a, "parent") for a in ARMS])
            ]
            if route == "native":
                pairs += [
                    (prefix + a, b)
                    for a, b in itertools.product(ARMS, ("untreated", "native/identity_dsp"))
                ]
            summary = {
                a.removeprefix(prefix) + "-vs-" + b.removeprefix(prefix): strict_paired_recordings(
                    rows, a, b
                )
                for a, b in pairs
            }
            deltas = effects(rows, prefix + "fresh64", prefix + "repeat64", "effect64")
            deltas += effects(rows, prefix + "fresh1", prefix + "repeat1", "effect1")
            summary["interaction"] = strict_paired_recordings(deltas, "effect64", "effect1")
            registered(
                summary, root / "assessment" / pop / role / corpus / origin / (route + ".json")
            )


def run(root):
    config = read(root / "registration.json")
    verify(config["hashes"])
    if (root / "endpoints").exists():
        raise ValueError("execution already started")
    plan = read(Path(config["prior"]) / "registration.json")
    parent = read(Path(plan["p74"]) / "registration.json")
    catalogs = sorted((Path(parent["repository"]) / "data/runs").glob("*/evaluation-catalog.jsonl"))
    assert_catalogs_unchanged(catalogs, plan["evaluation_catalogs"])
    rows, _ = load_sources(list(map(Path, parent["manifests"])))
    used = {
        s["row_id"]
        for bank in [*config["schedules"].values(), config["panel"].values()]
        for group in bank
        for s in group
    }
    clips = BoundedEnvelopeClips(
        {k: rows[k] for k in used}, Path(parent["detector"]), root / "cache", capacity=100
    )
    banks = {}
    for label, draws in config["schedules"].items():
        unique = {
            tuple((s["row_id"], s["start"], s["gain_db"]) for s in draw): draw for draw in draws
        }
        items = dict(zip(unique, batch_pool(unique.values(), clips), strict=True))
        banks[label] = [
            items[tuple((s["row_id"], s["start"], s["gain_db"]) for s in draw)] for draw in draws
        ]
    old = read(Path(config["prior"]) / "frozen.json")["endpoints"]
    train(config, banks, old, root)
    del banks
    records = evaluate(config, root, clips, parent, rows)
    assess(records, config, root)
    verify(config["hashes"])
    registered(
        {
            "files": {
                str(p): sha256_file(p)
                for p in root.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts and p.name != "run.log"
            }
        },
        root / "complete.json",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = args.output.resolve()
    # Claim this attempt before creating any failure record. A duplicate launch
    # must leave the registration and the active owner's evidence untouched.
    if args.mode == "prepare":
        if args.prior is None:
            parser.error("prepare requires --prior")
        output.mkdir(parents=True, exist_ok=False)
    else:
        registration = output / "registration.json"
        if not registration.is_file() or any(
            (output / name).exists() for name in ("endpoints", "complete.json", "failure.json")
        ):
            parser.error("run requires a fresh registered experiment")
        with (output / "execution-receipt.txt").open("x") as receipt:
            receipt.write(sha256_file(registration) + "\n")
    try:
        if args.mode == "prepare":
            prepare(args.prior.resolve(), output)
        else:
            run(output)
    except BaseException:
        if (
            output.is_dir()
            and not (output / "failure.json").exists()
            and not (output / "complete.json").exists()
        ):
            write_json_report({"traceback": traceback.format_exc()}, output / "failure.json")
        raise
