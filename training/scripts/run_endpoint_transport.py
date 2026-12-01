"""P87 frozen first-step and endpoint transport on P85-schedule-disjoint music."""

import argparse
import fcntl
import itertools
import json
import math
import os
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from data.audio_prep import align_codec_pair, encode_decode_ffmpeg, estimate_delay_samples
from data.causal_study import load_sources
from data.protocol import load_recipe_from_profile
from data.source_quality import inspect_master
from evaluation.longform_review import aliases, digest
from evaluation.reporting import sha256_file
from evaluation.rust_bridge import write_sxa
from evaluation.trainability_audit import assert_reserved_isolation
from models.fused_spectrum import BURN
from scripts.audit_fused_spectrum import snapshot
from scripts.run_anchored_pilot import verify
from scripts.run_band_training import isolated_rows, jsonl
from scripts.run_consistency_followup import read, registered
from scripts.run_longform_review import CODECS, checked_receipt, receipt
from scripts.run_spectral_attribution import catalogs


def artist(metadata):
    review = metadata["source_review"]
    return str(
        metadata.get("artist_id")
        or review.get("artist_id")
        or review.get("credited_author")
        or metadata.get("author")
        or "unknown"
    )


def choose(allowed, universe, count):
    eligible = {}
    for key, row in allowed.items():
        m = row["source_metadata"]
        review = m.get("source_review", {})
        q = m.get("source_quality", {})
        if (
            row["corpus"] == "music_library"
            and review.get("status") == "accepted"
            and review.get("commercial_training")
            and review.get("audio_sha256") == key
            and review.get("evidence")
            and m.get("decoded_pcm_sha256")
            and q.get("channels") == 2
            and q.get("duration_seconds", 0) >= 35
            and q.get("sample_rate", 0) >= 44100
            and not q.get("review_flags")
        ):
            eligible[key] = row
    chosen, genres, artists = [], Counter(), Counter()
    original_count = len(eligible)
    while eligible and len(chosen) < count:
        row = min(
            eligible.values(),
            key=lambda r: (
                genres[r["source_metadata"]["genre"]],
                artists[artist(r["source_metadata"])],
                digest([87, r["source_checksum"]]),
            ),
        )
        chosen.append(row)
        genres[row["source_metadata"]["genre"]] += 1
        artists[artist(row["source_metadata"])] += 1
        eligible = isolated_rows(
            eligible, {r["track_id"] for r in eligible.values()}, universe, [row]
        )
    if len(chosen) != count:
        raise ValueError("insufficient isolated reviewed stereo works")
    return chosen, original_count


def prepare(root, p86):
    checked_receipt(p86 / "prepared.json")
    checked_receipt(p86 / "freeze-complete.json")
    old = read(p86 / "registration.json")
    p85 = Path(old["prior"])
    checked_receipt(p85 / "prepare-complete.json")
    checked_receipt(p85 / "freeze-complete.json")
    c = read(p85 / "registration.json")
    repo = Path(c["repository"])
    p84 = read(Path(c["p84"]) / "registration.json")
    p83 = read(Path(p84["prior"]) / "registration.json")
    parent = read(Path(p83["p74"]) / "registration.json")
    rows, manifests = load_sources(list(map(Path, c["manifests"])))
    bank = {
        s["row_id"]
        for b in c["schedules"].values()
        for groups in b.values()
        for g in groups
        for s in g
    }
    review = read(Path(parent["review_schedule"]))
    protected = {review["specs"][i]["row_id"] for g in review["review"] for i in g}
    protected.update(s["row_id"] for g in c["short"].values() for s in g)
    protected.update(s["row_id"] for g in old["transfer"] for s in g)
    catalog_paths = sorted(set(catalogs(repo) + list((repo / "data/catalogs").glob("*.jsonl"))))
    external = [r for path in catalog_paths for r in jsonl(path)]
    reserved = [r for path in catalogs(repo) for r in jsonl(path)] + [
        rows[k] for k in bank | protected
    ]
    universe = list(
        {frozenset(aliases(r)): r for r in itertools.chain(rows.values(), external)}.values()
    )
    music = {
        r["source_checksum"]: r
        for r in rows.values()
        if r["corpus"] == "music_library" and r["split"] == "train"
    }
    allowed = isolated_rows(music, {r["track_id"] for r in music.values()}, universe, reserved)
    chosen, n = choose(allowed, universe, 18)
    assert_reserved_isolation(chosen, universe, reserved)
    schedule = read(Path(parent["schedule"]))["optimization"]
    parent_rows = {schedule["specs"][i]["row_id"] for g in schedule["draws"] for i in g}
    parent_tracks = {rows[k]["source_checksum"] for k in parent_rows}
    sources = [
        {
            **r["source_metadata"],
            "path": r["source_path"],
            "audio_sha256": r["source_checksum"],
            "track_id": r["track_id"],
            "split_group": r["split_group"],
            "manifest_row": r["row_id"],
            "sampled_by_parent": r["source_checksum"] in parent_tracks,
        }
        for r in chosen
    ]
    frozen = read(p85 / "frozen.json")
    first = read(p86 / "frozen.json")
    models = dict(c["control_graphs"])
    for seed, arm, origin in itertools.product(c["schedules"], ("fresh", "repeat"), c["origins"]):
        name = f"{seed}/{arm}/{origin}"
        models["32/" + name] = frozen["models"][name]
        models["1/" + name] = first["endpoints"][name + "/full"]["graph"]
    if len(models) != 20:
        raise ValueError("complete frozen trajectory and controls required")
    hashes = {str(p): sha256_file(p) for p in catalog_paths}
    hashes.update({p: c["hashes"][p] for p in (*manifests, c["binary"], c["ffmpeg"], c["profile"])})
    for path in models.values():
        hashes[path] = (first["hashes"] if path in first["hashes"] else frozen["hashes"])[path]
    for path in (parent["schedule"], parent["review_schedule"]):
        hashes[path] = parent["hashes"][path]
    for s in sources:
        hashes[s["path"]] = s["audio_sha256"]
        for e in s["source_review"]["evidence"]:
            hashes[e["path"]] = e["sha256"]
    for p in (
        p86 / "registration.json",
        p86 / "frozen.json",
        p85 / "registration.json",
        p85 / "frozen.json",
        repo / "docs/evaluation-protocol.md",
        repo / "docs/studies/spectral-attribution-p86.md",
    ):
        hashes[str(p)] = sha256_file(p)
    snapshot(root)
    hashes.update({str(p): sha256_file(p) for p in (root / "source").rglob("*") if p.is_file()})
    verify(hashes)
    reserve = root / "evaluation-catalog.jsonl"
    with reserve.open("x") as stream:
        for source in sources:
            stream.write(json.dumps(source, sort_keys=True) + "\n")
    hashes[str(reserve)] = sha256_file(reserve)
    registered(
        {
            "version": "soundex-p87-endpoint-transport-v1",
            "repository": str(repo),
            "sources": sources,
            "p85": str(p85),
            "p86": str(p86),
            "models": models,
            "origins": list(c["origins"]),
            "binary": c["binary"],
            "ffmpeg": c["ffmpeg"],
            "profile": c["profile"],
            "hashes": hashes,
            "evaluation_catalogs": list(map(str, catalogs(repo))),
            "isolation": {
                "p85_unique_sources": len({rows[k]["source_checksum"] for k in bank}),
                "p85_slots": sum(
                    len(g) for b in c["schedules"].values() for gs in b.values() for g in gs
                ),
                "eligible_train_music": len(allowed),
                "eligible_stereo_reviewed": n,
                "parent_exposed_selected": sum(s["sampled_by_parent"] for s in sources),
            },
            "selection": "18 reviewed stereo music works, matched by file/decoded/work transitive closure against every P85 schedule slot, P74 review, P84/P86 transfer and local evaluation catalogs. Greedily favor the least represented genre, then artist, then seeded SHA order. One connected work per selection. Original stereo channels together, even indices 25%/44.1 kHz, odd 65%/48 kHz of available 13-second clips. All three P85 codecs and clean input crossed with all recordings.",
            "routes": "Two parents plus all canonical step-1 and step-32 graphs, legacy and identity DSP. Freeze all inputs and evaluated support before scoring. No new training. Long native original-reference ten seconds after 88 actual input hops of warmup. Short six-stage MP3-64 and clean prefix 512 hops, score output hops [89,511), identical source start and byte-checked traced vs untraced PCM. Strict stereo v2 and equal recording weighting, resamples 2000 seed71. Equal weights for the three compressed codecs.",
            "hypothesis": "Primary descriptive replication for each same-seed/arm endpoint vs frozen parent: positive mean HF prediction power at magnitude OLA and negative mean at phase OLA. Report also first step on identical sources, direct stage-change intervals, raw/native sign changes, source counts, leave-one-out sensitivity and all four fresh vs repeat contrasts. Separate MR, SC, squared Hellinger, signed dynamics, calibrated magnitude, coherent and stereo metrics. No automatic qualification.",
            "overlap": "For the four linear Rust stages, extract >=8 kHz input-frame bins. Inverse FFT, multiply by actual synthesis Hann and divide each overlapping tail/head by summed squared windows. Report mean squared tail plus head, twice their mean product and total, against original clean frames. This HF-input component power differs from HF output-band STFT power. Check full-spectrum reconstructed stage PCM against existing P67 max 2^-14 and RMS 2e-5. No phase-share claim.",
        },
        root / "registration.json",
    )
    receipt([root / "registration.json", reserve], root / "registered.json")


def prepare_pairs(root, c):
    os.environ["PATH"] = str(Path(c["ffmpeg"]).parent) + os.pathsep + os.environ["PATH"]
    recipe = load_recipe_from_profile(Path(c["profile"]))
    codecs = [next(k for k in recipe.codecs if k.id == name) for name in CODECS]
    cases = []
    for i, s in enumerate(c["sources"]):
        directory = root / "inputs" / f"{i:02d}"
        directory.mkdir(parents=True)
        q = inspect_master(Path(s["path"]), s["audio_sha256"])
        if (
            q["review_flags"]
            or q["decoded_pcm_sha256"] != s["decoded_pcm_sha256"]
            or q["channels"] != 2
        ):
            raise ValueError("stereo source integrity changed")
        registered(q, directory / "quality.json")
        rate = (44100, 48000)[i % 2]
        sr = q["sample_rate"]
        start = int((q["duration_seconds"] - 13) * (0.25, 0.65)[i % 2] * sr)
        original, actual = sf.read(
            s["path"], start=start, frames=13 * sr, dtype="float32", always_2d=True
        )
        if actual != sr or original.shape != (13 * sr, 2):
            raise ValueError("incomplete simultaneous stereo source")
        divisor = math.gcd(sr, rate)
        clean = np.ascontiguousarray(
            resample_poly(original, rate // divisor, sr // divisor, axis=0), dtype=np.float32
        )
        origin = 2 * rate - (BURN - 1) * 128
        frames = math.ceil((BURN * 128 + 10 * rate) / 128) * 128
        reference = clean[origin : origin + frames]
        write_sxa(directory / "reference.sxa", reference, rate)
        for codec in [*codecs, None]:
            label = codec.id if codec else "identity"
            if codec:
                pair = align_codec_pair(
                    clean, encode_decode_ffmpeg(clean, rate, codec), rate, recipe
                )
                offset = pair.offset_samples
                lo = origin - max(0, -offset)
                matched = pair.clean[lo : lo + frames]
                wave = pair.degraded[lo : lo + frames]
            else:
                offset = 0
                matched = wave = reference
            if not np.array_equal(matched, reference) or wave.shape != reference.shape:
                raise ValueError("codec or clean role changed original reference support")
            residual = [
                estimate_delay_samples(
                    matched[:, ch],
                    wave[:, ch],
                    rate,
                    max_offset_samples=4,
                    correlation_samples=65536,
                )
                for ch in range(2)
            ]
            if any(abs(d) > recipe.alignment.residual_tolerance_samples for d in residual):
                raise ValueError("physical-channel residual alignment")
            caseid = f"{i:02d}-{label}"
            input_path = directory / (label + ".sxa")
            write_sxa(input_path, wave, rate)
            short = label in (CODECS[0], "identity")
            if short:
                write_sxa(directory / (label + "-short.sxa"), wave[: 512 * 128], rate)
            cases.append(
                {
                    "id": caseid,
                    "index": i,
                    "source": s["audio_sha256"],
                    "role": "paired" if codec else "identity",
                    "codec": label,
                    "rate": rate,
                    "input": str(input_path),
                    "ref": str(directory / "reference.sxa"),
                    "short_input": str(directory / (label + "-short.sxa")) if short else None,
                    "score_source_time": start / sr + 2,
                    "offset": offset,
                    "residual": list(map(int, residual)),
                }
            )
    registered(cases, root / "cases.json")
    receipt(
        [root / "cases.json", *(p for p in (root / "inputs").rglob("*") if p.is_file())],
        root / "pairs.json",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "pairs", "render", "assess"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.mode == "prepare":
        if not args.prior:
            parser.error("prepare needs --prior P86 root")
        root.mkdir(parents=True, exist_ok=False)
    with (root / (args.mode + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.mode == "prepare":
                prepare(root, args.prior.resolve())
                return
            checked_receipt(root / "registered.json")
            c = read(root / "registration.json")
            if list(map(str, catalogs(Path(c["repository"])))) != c["evaluation_catalogs"]:
                raise ValueError("evaluation reservations changed")
            verify(c["hashes"])
            if args.mode == "pairs":
                if (root / "pairs.json").exists():
                    checked_receipt(root / "pairs.json")
                else:
                    prepare_pairs(root, c)
                return
            checked_receipt(root / "pairs.json")
            from scripts.review_endpoint_transport import assess, render_case

            cases = read(root / "cases.json")
            if args.mode == "render":
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    for name in pool.map(render_case, ((root, c, case) for case in cases)):
                        print("completed", name, flush=True)
                receipt(
                    [root / "renders" / case["id"] / "complete.json" for case in cases],
                    root / "renders.json",
                )
            else:
                checked_receipt(root / "renders.json")
                assess(root, c, cases)
        except BaseException:
            failure = root / (args.mode + "-failure.json")
            if not failure.exists():
                registered({"traceback": traceback.format_exc()}, failure)
            raise


if __name__ == "__main__":
    main()
