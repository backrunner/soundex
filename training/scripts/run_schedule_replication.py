"""P85 replicated source-time schedules with a prospective music reservation."""

import argparse
import fcntl
import itertools
import random
import subprocess
import traceback
from collections import defaultdict
from pathlib import Path

import torch

from data.broad_coverage import BoundedEnvelopeClips
from data.causal_study import SAMPLES, load_sources
from evaluation.adapter_runtime import export
from evaluation.longform_review import (
    history_files,
    publisher_evidence,
    select_sources,
    source_candidates,
)
from evaluation.reporting import sha256_file, write_json_report
from evaluation.trainability_audit import assert_reserved_isolation
from scripts.audit_fused_spectrum import snapshot
from scripts.audit_phase_routing import continued
from scripts.run_anchored_pilot import verify
from scripts.run_band_capacity_training import update
from scripts.run_band_training import assert_catalogs_unchanged, isolated_rows, jsonl
from scripts.run_causal_study import atomic_save
from scripts.run_consistency_followup import read, registered
from scripts.run_continuation_factorial import batch_pool, matched_windows
from scripts.run_longform_review import checked_receipt, prepare_pairs
from scripts.summarize_guarded_transfer import coverage

SEEDS = (851, 852)
STEPS = 32


def schedule(rows, seed):
    by_corpus = defaultdict(lambda: defaultdict(list))
    for row in sorted(rows.values(), key=lambda x: x["row_id"]):
        if row["length_samples"] >= 3 * SAMPLES + 1024:
            by_corpus[row["corpus"]][row["track_id"]].append(row)
    rng = random.Random(seed)
    pools = {
        k: rng.sample(sorted(g), 64 if k == "music_library" else 16) for k, g in by_corpus.items()
    }
    specs, draws = [], []
    for index in range(16):
        draw = []
        for corpus, n in (("music_library", 4), ("speech_library", 1)):
            for track in pools[corpus][n * index : n * (index + 1)]:
                options = by_corpus[corpus][track]
                row = rng.choices(options, weights=[r["sampling_weight"] for r in options])[0]
                draw.append(len(specs))
                specs.append(
                    {
                        "row_id": row["row_id"],
                        "start": rng.randrange(row["length_samples"] - SAMPLES + 1),
                        "gain_db": 0.0,
                    }
                )
        draws.append(draw)
    return matched_windows({"specs": specs, "draws": draws}, rows, list(range(16)) * 8, seed=seed)


def prepare(root, p84, ffmpeg):
    repo = Path(__file__).resolve().parents[2]
    p84plan = read(p84 / "registration.json")
    p83 = read(Path(p84plan["prior"]) / "registration.json")
    p74 = Path(p83["p74"])
    old = read(p74 / "registration.json")
    catalog_path = repo / "data/catalogs/current-approved.jsonl"
    catalog = jsonl(catalog_path)
    histories = history_files(repo / "data")
    eligible, excluded = source_candidates(catalog, histories)
    reviewed = []
    for row in eligible:
        try:
            proof = publisher_evidence(row)
        except (KeyError, ValueError) as error:
            excluded.append({"id": row["id"], "reason": str(error)})
        else:
            reviewed.append({**row, "evaluation_rights_evidence": proof})
    sources = select_sources(reviewed, per_genre=3, per_author=3)
    if not sources:
        raise ValueError("no eligible source-disjoint music")
    rows, manifests = load_sources(list(map(Path, old["manifests"])))
    short = {str(d): p84plan["panel"][str(d)] for d in p84plan["transfer"]}
    catalogs = sorted((repo / "data/runs").glob("*/evaluation-catalog.jsonl"))
    reserved = [r for f in catalogs for r in jsonl(f)] + sources
    rev = read(Path(old["review_schedule"]))
    reserved.extend(rows[rev["specs"][i]["row_id"]] for draw in rev["review"] for i in draw)
    reserved.extend(rows[s["row_id"]] for group in short.values() for s in group)
    eligible_rows = isolated_rows(
        rows, {r["track_id"] for r in rows.values()}, list(rows.values()) + catalog, reserved
    )
    banks = {str(seed): schedule(eligible_rows, seed) for seed in SEEDS}
    exposure = {}
    for seed, bank in banks.items():
        for label, groups in bank.items():
            samples = [{"spec": s, "row": rows[s["row_id"]]} for group in groups for s in group]
            assert_reserved_isolation(
                [s["row"] for s in samples], list(rows.values()) + catalog, reserved
            )
            exposure[seed + "/" + label] = coverage([{"samples": {"train": samples}}], "train")
    origins = {name: e for name, e in p84plan["origins"].items() if name.endswith("-magnitude")}
    if len(origins) != 2:
        raise ValueError("both frozen magnitude origins required")
    longform = p74 / "longform-recheck"
    graph_receipt = read(longform / "endpoints.json")
    graphs = {
        k: v
        for k, v in read(longform / "registration.json")["models"].items()
        if k in {*origins, "legacy", "identity_dsp"}
    }
    hashes = {**{str(p): sha256_file(p) for p in histories}, **manifests}
    for e in origins.values():
        hashes[e["path"]] = e["sha256"]
    for path in graphs.values():
        hashes[path] = graph_receipt["files"][path]
    for path in (old["detector"], old["binary"], old["review_schedule"]):
        hashes[path] = p83["hashes"][path]
    for row in sources:
        hashes[row["path"]] = row["audio_sha256"]
        hashes[row["source_metadata_path"]] = sha256_file(Path(row["source_metadata_path"]))
    profile = repo / "training/configs/music_library.yaml"
    for path in (
        profile,
        ffmpeg,
        p84 / "registration.json",
        p84 / "complete.json",
        p84 / "records.json",
        p74 / "registration.json",
        repo / "docs/evaluation-protocol.md",
        repo / "docs/studies/continuation-factorial-p84.md",
        catalog_path,
    ):
        hashes[str(path)] = sha256_file(path)
    if (
        read(p84 / "complete.json")["files"][str(p84 / "records.json")]
        != hashes[str(p84 / "records.json")]
    ):
        raise ValueError("P84 control record drift")
    snapshot(root)
    for path in (root / "source").rglob("*"):
        if path.is_file():
            hashes[str(path)] = sha256_file(path)
    reserve = root / "evaluation-catalog.jsonl"
    with reserve.open("x") as stream:
        import json

        for row in sources:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    hashes[str(reserve)] = sha256_file(reserve)
    verify(hashes)
    registered(
        {
            "format": "soundex-p85-schedule-replication-v1",
            "repository": str(repo),
            "p84": str(p84),
            "histories": list(map(str, histories)),
            "eligible_count": len(reviewed),
            "excluded": excluded,
            "evaluation_catalogs": list(map(str, [*catalogs, reserve])),
            "sources": sources,
            "profile": str(profile),
            "ffmpeg": str(ffmpeg),
            "ffmpeg_version": subprocess.check_output(
                [str(ffmpeg), "-version"], text=True
            ).splitlines()[0],
            "hashes": hashes,
            "origins": origins,
            "control_graphs": graphs,
            "schedules": banks,
            "coverage": exposure,
            "short": short,
            "manifests": old["manifests"],
            "binary": old["binary"],
            "detector": old["detector"],
            "budget": "Two independent source/time RNG seeds x two fully trained P74 magnitude origins x repeated/fresh. Eight 32-step trajectories, four draws per step, 80:20 paired music/speech with parallel identity roles. Sixteen 5-recording batches times eight passes; target about twice P84 unique TRAIN support, disclose actual union. Adam inherited first moment coefficient .9^32=.0343 vs .1853 at 16. Late 1024-step P74 training means fluctuate and P84 fit risk falls slightly on repetition; these curves establish no convergence. Fixed diagnostic continuation, no interim scoring or selection.",
            "freeze": "Reserve source file/PCM/work aliases before optimization; use same physical source, rate, codec, channel, gain and supervision geometry in each matched slot. Canonical Adam 1e-5 and original objective. Complete all eight endpoint and ONNX hashes before any scoring.",
            "selection": "Fixed P55 rare-genre/hash order, max 3 per genre and 3 per named author, all eligible selected under caps. Primary ten seconds per source with two seconds prelude, excerpt=source_index modulo 2, every source crossed with MP3 64, AAC 96 and Vorbis q3 plus identity. Fixed MP3 subset for raw trace versus native stage. No independent artist/region claims.",
            "assessment": "Primary fresh minus repeated native paired music, within schedule and training seed: MR and HF SC with strict v2 recording-paired bootstrap 2000 seed71. Check joint direction at every replicate and interval support, shape, absolute magnitude, envelope and temporal errors, coherent/PCM, stereo mid/side, clean, codec-specific and every adverse recording. Compare each endpoint with parent, untreated, legacy and actual identity DSP. Short P84 music/speech recheck separately. No automatic release or practical margin. Data prepared before scoring. New long-form panel becomes exposed after this comparison.",
        },
        root / "registration.json",
    )
    print("registered", len(sources), "prospective works", flush=True)


def check_reservations(c):
    assert_catalogs_unchanged(
        sorted((Path(c["repository"]) / "data/runs").glob("*/evaluation-catalog.jsonl")),
        c["evaluation_catalogs"],
    )


def train(root, c, seed):
    bank = c["schedules"][seed]
    rows, _ = load_sources(list(map(Path, c["manifests"])))
    used = {s["row_id"] for groups in bank.values() for group in groups for s in group}
    clips = BoundedEnvelopeClips(
        {k: rows[k] for k in used}, Path(c["detector"]), root / "cache" / seed, capacity=80
    )
    for arm, groups in bank.items():
        models = {}
        for origin, e in c["origins"].items():
            directory = root / "training" / seed / arm / origin
            if (directory / "complete.json").exists():
                checked_receipt(directory / "complete.json")
                continue
            if directory.exists():
                raise ValueError(f"incomplete endpoint retained in {directory}")
            saved = torch.load(e["path"], weights_only=False, map_location="cpu")
            model, optimizer = continued(saved)
            models[origin] = (model, optimizer, [])
        if not models:
            continue
        for step in range(STEPS):
            items = batch_pool(groups[step * 4 : step * 4 + 4], clips)
            for model, opt, history in models.values():
                history.append(update(model, items, opt))
            if (step + 1) % 8 == 0:
                print(seed, arm, step + 1, flush=True)
        for origin, (model, opt, history) in models.items():
            name = seed + "/" + arm + "/" + origin
            directory = root / "training" / name
            directory.mkdir(parents=True, exist_ok=False)
            endpoint = directory / "endpoint.pth"
            atomic_save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "steps": history,
                    "parent": c["origins"][origin],
                },
                endpoint,
            )
            export(model.eval(), directory)
            graph = directory / "diagnostic.onnx"
            registered(
                {
                    "files": {
                        str(p): sha256_file(p) for p in (endpoint, graph, directory / "report.json")
                    }
                },
                directory / "complete.json",
            )


def freeze(root, c):
    paths = dict(c["control_graphs"])
    hashes = {}
    for seed, arm, origin in itertools.product(c["schedules"], ("repeat", "fresh"), c["origins"]):
        name = f"{seed}/{arm}/{origin}"
        path = root / "training" / name
        receipt = read(path / "complete.json")["files"]
        verify(receipt)
        saved = torch.load(path / "endpoint.pth", weights_only=False, map_location="cpu")
        if len(saved["steps"]) != STEPS or not all(
            torch.isfinite(v).all() for v in saved["model"].values()
        ):
            raise ValueError("invalid endpoint")
        parent = torch.load(c["origins"][origin]["path"], weights_only=False, map_location="cpu")
        for k, v in saved["optimizer"]["state"].items():
            if int(v["step"] - parent["optimizer"]["state"][k]["step"]) != STEPS or not all(
                torch.isfinite(v[m]).all() for m in ("exp_avg", "exp_avg_sq")
            ):
                raise ValueError("invalid persistent Adam state")
        paths[name] = str(path / "diagnostic.onnx")
        hashes.update(receipt)
    registered(
        {
            "models": paths,
            "hashes": {**hashes, **{v: c["hashes"][v] for v in c["control_graphs"].values()}},
        },
        root / "frozen.json",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "pairs", "train", "freeze"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--seed", choices=tuple(map(str, SEEDS)))
    args = parser.parse_args()
    root = args.output.resolve()
    if args.mode == "prepare":
        if not (args.prior and args.ffmpeg):
            parser.error("prepare requires --prior and --ffmpeg")
        root.mkdir(parents=True, exist_ok=False)
    elif args.mode == "train" and not args.seed:
        parser.error("train requires --seed")
    torch.set_num_threads(1)
    tag = args.mode + ("-" + args.seed if args.seed else "")
    with (root / (tag + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / (tag + "-complete.json")).exists():
            checked_receipt(root / (tag + "-complete.json"))
            return
        try:
            if args.mode == "prepare":
                prepare(root, args.prior.resolve(), args.ffmpeg.resolve())
                files = [root / "registration.json", root / "evaluation-catalog.jsonl"]
            else:
                checked_receipt(root / "prepare-complete.json")
                c = read(root / "registration.json")
                check_reservations(c)
                verify(c["hashes"])
                if args.mode == "pairs":
                    prepare_pairs(c, root)
                    files = [root / "prepared.json", root / "cases.json"]
                elif args.mode == "train":
                    checked_receipt(root / "pairs-complete.json")
                    train(root, c, args.seed)
                    files = list((root / "training" / args.seed).glob("*/*/complete.json"))
                else:
                    freeze(root, c)
                    files = [root / "frozen.json"]
            registered(
                {"files": {str(p): sha256_file(p) for p in files}}, root / (tag + "-complete.json")
            )
        except BaseException:
            path = root / (tag + "-failure.json")
            if not path.exists():
                write_json_report({"traceback": traceback.format_exc()}, path)
            raise


if __name__ == "__main__":
    main()
