"""P101 exact three-action opportunity on adjacent native time-frequency patches."""

import argparse
import hashlib
import itertools
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from evaluation.rendered_patch import (
    CLEAN,
    CODES,
    FOLLOW,
    HOPS,
    PRIMARY,
    alternatives,
    direct_rms,
    intervene,
    native_arrays,
    player,
    select,
)
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.rust_bridge import read_sxa, write_sxa
from scripts.audit_crossover_attribution import replay, shadow_scores
from scripts.audit_fused_spectrum import snapshot
from scripts.review_hf_level_change import START, scores
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import POLICY
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_signed_correction import inventory


def prepare(root, p100):
    checked_receipt(p100 / "evidence-complete.json")
    old = read(p100 / "registration.json")
    c = read(Path(old["p96"]) / "registration.json")
    if not inventory(c):
        raise ValueError("reserved source inventory changed")
    root.mkdir(parents=True, exist_ok=False)
    snapshot(root)
    graphs = {
        (s, o): Path(old["p97"]) / "graphs" / s / "spectral" / o / "diagnostic.onnx"
        for s, o in itertools.product(c["schedules"], c["origins"])
    }
    tasks = []
    for (seed, origin), graph in graphs.items():
        for cohort, cases in (("cross", c["probes"]), ("aac", c["aac"])):
            for case in cases:
                if cohort == "cross" and (case["seed"] == seed or not case["other_unexposed"]):
                    continue
                src = (
                    Path(c["p94"]) / "inputs" / case["id"] / "paired.sxa"
                    if cohort == "cross"
                    else Path(case["input"])
                )
                ref = src.with_name("clean.sxa") if cohort == "cross" else Path(case["ref"])
                tasks.append(
                    dict(
                        seed=seed,
                        origin=origin,
                        cohort=cohort,
                        case=case["id"],
                        source=case["source"],
                        codec=case["codec"],
                        rate=case["rate"],
                        graph=str(graph),
                        input=str(src),
                        ref=str(ref),
                    )
                )
    paths = set(graphs.values()) | {
        Path(c["binary"]),
        p100 / "evidence-complete.json",
        Path(old["p96"]) / "registration.json",
    }
    paths.update(Path(t[k]) for t in tasks for k in ("input", "ref"))
    paths.update(f for f in (root / "source").rglob("*") if f.is_file())
    if len(tasks) != 154:
        raise ValueError("unexpected transfer panel")
    registered(
        dict(
            prior=str(p100),
            binary=c["binary"],
            p96=old["p96"],
            tasks=tasks,
            hashes={str(f): sha256_file(f) for f in sorted(paths)},
            design="Zero optimizer updates. Fixed first 256 native hops on both roles. Score native samples 89*128 through 255*128 exclusive against original shifted by 128. Editable compressed or clean support determined independently by each role's native active flag, >=8kHz and weight<1. Partition hops [89,172) and [172,255), frequencies [8k,16k) and [16k,Nyquist]. One action per rectangle shared by physical channels. Exhaust all 81 F/O/R policies, fixed order follows then observes then bounded opposite. Original phase, other bins, full synthesis state and startup are retained. Follow PCM must equal the original P97 localized Rust stream sample-for-sample on every role. Count exact-identical tapes only once.",
            decision="Select separately per paired case by strict improvement on all three rendered metrics; minimize rendered magnitude. Joint-clean additionally requires the identical policy on the clean role not to raise HF magnitude or full PCM RMS vs P97. Compare to its 16 F/O-only choices, unconstrained magnitude, direct editable magnitude, forced uniform actions, untreated and actual identity DSP. Report exact ceiling within this finite per-case family, not a general oracle. Ties use lexicographic action order. A transferable training target is worth testing only if, for every cross cell, all three joint-clean mean errors fall and its incremental HF magnitude gain over the F/O-only oracle has a recording-bootstrap 95% interval below zero. This is a learnability-study trigger, never model acceptance.",
            controls="For each held-out source of each development cell, select a single constant policy on all other source means with the same paired/clean constraints; fallback FFFF. Apply it unaltered to the excluded source. Keep per-case, per-source, per-codec and stereo recheck counts, all errors, interval/zero widths and tradeoffs. Same 2,000 seed-71 paired recording bootstrap. AAC first 256 hops including history are shorter exposed rechecks. Raw model OLA and full protocol-v2 final metrics for selected actions and identity. No new listening, live runtime or unseen data.",
        ),
        root / "registration.json",
    )


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def raw_wave(report):
    return (
        np.asarray([[c["raw_ola"] for c in h["dsp"]] for h in report["traces"]], np.float32)
        .transpose(0, 2, 1)
        .reshape(-1, report["channels"])
    )


def case_study(args):
    root, binary, t = args
    torch.set_num_threads(1)
    dest = root / "cases" / t["seed"] / t["origin"] / t["cohort"] / t["case"]
    dest.mkdir(parents=True, exist_ok=True)
    mark = dest / "complete.json"
    if mark.exists():
        checked_receipt(mark)
        return mark
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        inp, rate = read_sxa(t["input"])
        clean, sr = read_sxa(t["ref"])
        if sr != rate or rate != t["rate"] or inp.shape != clean.shape or len(inp) < HOPS * 128:
            raise ValueError("unaligned paired input")
        target = clean[START - 128 : (HOPS - 2) * 128]
        region = slice(START, (HOPS - 1) * 128)
        role_data = {}
        geometry = {}
        extra = {}
        for role, pcm in (("clean", clean), ("paired", inp)):
            path = d / (role + ".sxa")
            write_sxa(path, pcm[: HOPS * 128], rate)
            _, trace = replay(binary, t["graph"], path, "current", "stages")
            obs, pred, patch = native_arrays(trace)
            if role == "clean":
                reference = obs
            baseline, _ = replay(binary, t["graph"], path, POLICY, None)
            opts = alternatives(obs, pred)
            waves, grid, digests = {}, {}, {}
            for code in CODES:
                tape = intervene(pred, opts, patch, code)
                key = digest(tape)
                if key not in waves:
                    graph = d / "player.onnx"
                    graph.write_bytes(player(tape))
                    wave, _ = replay(binary, str(graph), path, POLICY, None)
                    actual = wave[region]
                    if code == FOLLOW:
                        np.testing.assert_array_equal(wave, baseline)
                    v = shadow_scores(actual, target, rate)
                    v["full_pcm_error_rms"] = float(
                        np.sqrt(np.mean((actual.astype(float) - target) ** 2))
                    )
                    v["direct_magnitude_rms"] = direct_rms(tape, reference, patch)
                    waves[key] = (v, actual)
                digests[code] = key
                grid[code] = waves[key][0]
            role_data[role] = (path, pred, opts, patch, obs, digests, waves, grid)
            geometry[role] = dict(
                eligible=[int((patch == i).sum()) for i in range(4)],
                unique_tapes=len(waves),
                distinct_outputs=len({digest(w[1]) for w in waves.values()}),
                bit_exact_follow=True,
            )
            if role == "paired":
                clean_patch = role_data["clean"][3]
                geometry[role]["compressed_only_bins"] = int(
                    ((patch >= 0) & (clean_patch < 0)).sum()
                )
            extra[role] = {
                "raw_follow": raw_wave(trace)[region],
                "dry": pcm[START - 128 : (HOPS - 2) * 128],
            }
            del trace
        grid = {code: {role: v[-1][code] for role, v in role_data.items()} for code in CODES}
        choices = select(grid)
        details = []
        for role, (path, pred, opts, patch, obs, digests, waves, _) in role_data.items():
            extras = extra[role]
            native, raw = {}, {}
            graph = d / "player.onnx"
            for key, code in [*choices.items(), ("identity", None), ("untreated", None)]:
                tape = None
                if key == "untreated":
                    q = digest(extras["dry"])
                    audio = extras["dry"]
                elif key == "identity":
                    q = "identity"
                    tape = obs
                    graph.write_bytes(player(tape))
                    output, _ = replay(binary, str(graph), path, POLICY, None)
                    audio = output[region]
                else:
                    q = digests[code]
                    audio = waves[q][1]
                if q not in native:
                    native[q] = scores(audio, target, rate)[0]
                    if code is not None:
                        for k in (*PRIMARY, "full_pcm_error_rms"):
                            np.testing.assert_allclose(
                                native[q][k], grid[code][role][k], rtol=1e-10, atol=1e-25
                            )
                details.append(dict(role=role, stage="native", path=key, scores=native[q]))
                if key == "untreated":
                    continue
                if q not in raw:
                    if code is not None and q == digests[FOLLOW]:
                        audio = extras["raw_follow"]
                    else:
                        if tape is None:
                            tape = intervene(pred, opts, patch, code)
                        graph.write_bytes(player(tape))
                        _, trace = replay(binary, str(graph), path, "current", "stages")
                        audio = raw_wave(trace)[region]
                        del trace
                    raw[q] = scores(audio, target, rate)[0]
                details.append(dict(role=role, stage="raw", path=key, scores=raw[q]))
        f = dest / "results.json"
        registered(dict(task=t, grid=grid, choices=choices, geometry=geometry, detail=details), f)
        receipt([f], mark)
    return mark


def leave_recording_out(group):
    """Choose a reference-independent constant action using only the other recordings."""
    fields = [("paired", k) for k in (*PRIMARY, "direct_magnitude_rms")] + [
        ("clean", k) for k in CLEAN
    ]
    by_source = {}
    for row in group:
        matrix = [[row["grid"][code][role][k] for role, k in fields] for code in CODES]
        by_source.setdefault(row["task"]["source"], []).append(matrix)
    sources = sorted(by_source)
    matrix = np.array([np.mean(by_source[s], axis=0) for s in sources])
    result = {}
    for index, source in enumerate(sources):
        training_mean = matrix[np.arange(len(sources)) != index].mean(axis=0)
        candidates = {}
        for code, values in zip(CODES, training_mean, strict=True):
            candidate = {"paired": {}, "clean": {}}
            for (role, key), value in zip(fields, values, strict=True):
                candidate[role][key] = value
            candidates[code] = candidate
        result[source] = select(candidates)["joint_clean"]
    return result


def assess(root, reg, markers):
    data = [read(f.parent / "results.json") for f in markers]
    if len(markers) != len(reg["tasks"]) or len(set(markers)) != len(markers):
        raise ValueError("incomplete registered grid")
    files = []
    gates = []
    for seed, origin, cohort in sorted(
        {(t["seed"], t["origin"], t["cohort"]) for t in reg["tasks"]}
    ):
        group = [
            x
            for x in data
            if (x["task"]["seed"], x["task"]["origin"], x["task"]["cohort"])
            == (seed, origin, cohort)
        ]
        loo = leave_recording_out(group)
        rows = []
        detail = []
        for x in group:
            task = x["task"]
            for arm, code in {**x["choices"], "other_recordings": loo[task["source"]]}.items():
                for role, values in x["grid"][code].items():
                    rows.append(
                        dict(
                            source=task["source"],
                            case=task["case"],
                            codec=task["codec"],
                            path=arm + "/" + role,
                            scores=values,
                        )
                    )
            detail.extend(
                dict(
                    source=task["source"],
                    case=task["case"],
                    path="/".join([a["path"], a["role"], a["stage"]]),
                    scores=a["scores"],
                )
                for a in x["detail"]
            )
        pairs = [
            (arm, "follow") for arm in [*group[0]["choices"], "other_recordings"] if arm != "follow"
        ] + [("joint_clean", "no_reverse")]
        compact = {
            role: {
                a + "-vs-" + b: strict_paired_recordings(rows, a + "/" + role, b + "/" + role)
                for a, b in pairs
            }
            for role in ("paired", "clean")
        }
        thorough = {}
        for role, stage, ctrl in itertools.product(
            ("paired", "clean"), ("raw", "native"), ("follow", "identity", "untreated")
        ):
            if stage == "raw" and ctrl == "untreated":
                continue
            suff = "/" + role + "/" + stage
            thorough["joint_clean-vs-" + ctrl + suff] = strict_paired_recordings(
                detail, "joint_clean" + suff, ctrl + suff
            )
        per_codec = {}
        for codec in sorted({r["codec"] for r in rows}):
            subset = [r for r in rows if r["codec"] == codec]
            per_codec[codec] = strict_paired_recordings(
                subset, "joint_clean/paired", "follow/paired"
            )
        checks = [compact["paired"]["joint_clean-vs-follow"][k]["mean_delta"] < 0 for k in PRIMARY]
        extra = compact["paired"]["joint_clean-vs-no_reverse"][PRIMARY[0]][
            "paired_source_bootstrap_95"
        ]
        f = root / "summary" / seed / origin / (cohort + ".json")
        f.parent.mkdir(parents=True, exist_ok=True)
        registered(
            dict(
                compact=compact,
                full=thorough,
                codec=per_codec,
                other_recordings=loo,
                cases=[
                    dict(
                        case=x["task"]["case"],
                        source=x["task"]["source"],
                        choices=x["choices"],
                        geometry=x["geometry"],
                    )
                    for x in group
                ],
            ),
            f,
        )
        files.append(f)
        gates.append(
            dict(
                seed=seed,
                origin=origin,
                cohort=cohort,
                three_lower=all(checks),
                added_reversal=extra[1] < 0,
            )
        )
    f = root / "decision.json"
    registered(
        dict(
            cells=gates,
            study_trigger=all(
                v["three_lower"] and v["added_reversal"] for v in gates if v["cohort"] == "cross"
            ),
        ),
        f,
    )
    receipt(markers, root / "cases-complete.json")
    receipt(
        [root / "registration.json", root / "cases-complete.json", f, *files],
        root / "complete.json",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "score"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prior", type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    root = a.output.resolve()
    if a.mode == "prepare":
        return prepare(root, a.prior.resolve())
    reg = read(root / "registration.json")
    verify(reg["hashes"])
    if Path(__file__).resolve().parents[1] != root / "source/training" or not inventory(
        read(Path(reg["p96"]) / "registration.json")
    ):
        raise ValueError("registered code or reserved sources changed")
    with ProcessPoolExecutor(a.workers) as pool:
        marks = []
        for mark in pool.map(
            case_study, [(root, reg["binary"], t) for t in reg["tasks"]], chunksize=1
        ):
            marks.append(mark)
            if len(marks) % 16 == 0:
                print("completed", len(marks), flush=True)
    assess(root, reg, marks)


if __name__ == "__main__":
    main()
