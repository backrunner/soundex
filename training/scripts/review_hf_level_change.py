"""P90 frozen native TRAIN diagnostics and the complete exposed P89 AAC recheck."""

import argparse
import fcntl
import itertools
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from evaluation.hf_level_change import change_components
from evaluation.native_shape_inputs import paired_features
from evaluation.realized_relation_updates import scores_v2
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.rust_bridge import read_sxa, write_sxa
from models.fused_spectrum import BURN
from models.hf_level_change import hf_change_risks
from models.raw_hf_shape import hf_shape_risk
from scripts.audit_phase_routing import continued
from scripts.audit_phase_transport import execute
from scripts.review_endpoint_transport import native, positive_flux, wave_metrics
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_continuation_factorial import batch_pool
from scripts.run_hf_level_change import terms
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import clips_for

START = BURN * 128
SCREEN = (
    "hf_dynamics_error_rms",
    "level_rise_rms",
    "level_fall_rms",
    "hf_shape",
    "shape_change_power",
)


@torch.no_grad()
def fit_review(root, c):
    values = {}
    markers = []
    for seed, bank in c["schedules"].items():
        clips = clips_for(root, c, seed, "review")
        by_slot = {(r["group"], r["slot"]): r for r in c["probes"] if r["seed"] == seed}
        for group, offset in (("first", 0), ("last", len(bank) - 4)):
            batches = batch_pool(bank[offset : offset + 4], clips)
            features = paired_features(Path(c["prior"]), c, seed, offset, batches)
            for i, (obj, _) in enumerate(batches, offset):
                b = obj.batch
                for j in range(5):
                    row = by_slot[i, j]
                    d = root / "inputs" / row["id"]
                    d.mkdir(parents=True, exist_ok=True)
                    clean = b["pcm"][j + 5]
                    if not torch.equal(b["clean_wave"][j, 128:], clean[:-128]) or not torch.equal(
                        b["clean_wave"][j], b["clean_wave"][j + 5]
                    ):
                        raise ValueError("clean original and supervision timeline drift")
                    for role, pcm in (("paired", b["pcm"][j]), ("clean", clean)):
                        path = d / (role + ".sxa")
                        write_sxa(path, pcm.numpy(), row["rate"])
                        markers.append(path)
            for origin, parent in c["origins"].items():
                model, _ = continued(
                    torch.load(parent["path"], weights_only=False, map_location="cpu")
                )
                for arm in ("parent", "control", "shape", "bins", "level"):
                    if arm != "parent":
                        base = Path(c["prior"]) if arm in ("control", "shape") else root
                        st = torch.load(
                            base / "training" / seed / arm / origin / "endpoint.pth",
                            map_location="cpu",
                            weights_only=False,
                        )
                        model.load_state_dict(st["model"])
                    scores = [
                        terms(model, *item, x) for item, x in zip(batches, features, strict=True)
                    ]
                    values[f"{seed}/{group}/{origin}/{arm}"] = dict(
                        zip(
                            ("base", "static", "level", "bins"),
                            (mean(map(float, col)) for col in zip(*scores, strict=True)),
                            strict=True,
                        )
                    )
    registered(values, root / "common-fit.json")
    receipt([root / "common-fit.json", *markers], root / "inputs.json")


@torch.no_grad()
def scores(wave, reference, rate):
    x, y = (torch.from_numpy(np.ascontiguousarray(v.T)).double() for v in (wave, reference))
    rates = torch.full((len(x), 1), rate)
    if len(x) == 1:
        metrics = scores_v2(x, y, rates)[0]
        a, b = (positive_flux(v, rate) for v in (wave, reference))
        attack = float(np.sqrt(np.mean(np.square(a - b).sum(-1))))
        ref = float(np.sqrt(np.mean(np.square(b).sum(-1))))
        metrics.update(
            hf_attack_error_rms=attack, hf_attack_relative=attack / ref if ref > 1e-12 else None
        )
    else:
        metrics, _ = wave_metrics(wave, reference, rate)
    lvl, bins = hf_change_risks(x, y, rates)
    metrics.update(
        level_risk=float(lvl.mean()),
        bins_risk=float(bins.mean()),
        static_risk=float(hf_shape_risk(x, y, rates).mean()),
    )
    decomposition, per_size = change_components(wave, reference, rate)
    rms = mean(v["total_change_power"] ** 0.5 for v in per_size.values())
    if not np.isclose(rms, metrics["hf_spectral_dynamics_error_rms"], rtol=1e-10, atol=1e-15):
        raise ValueError("dynamics power disagrees with protocol v2")
    return {**metrics, **decomposition}, per_size


def render(task, *, frame_scorer=None):
    root, binary, models, case, role, p89 = task
    torch.set_num_threads(1)
    aac = role == "aac"
    case_id = case["id"] + "-" + role
    d = root / "renders" / case_id
    if (d / "complete.json").is_file():
        checked_receipt(d / "complete.json")
        return case_id
    d.mkdir(parents=True, exist_ok=True)
    input_path = Path(case["input"]) if aac else root / "inputs" / case["id"] / (role + ".sxa")
    ref_path = Path(case["ref"]) if aac else input_path.with_name("clean.sxa")
    dry, rate = read_sxa(input_path)
    ref, sr = read_sxa(ref_path)
    if rate != sr or rate != case["rate"] or dry.shape != ref.shape:
        raise ValueError("unmatched native case")
    n = 10 * rate if aac else len(ref) - START - 128
    target = ref[START - 128 : START - 128 + n]
    rows = []

    def add(name, stage, pcm):
        vals, components = scores(pcm, target, rate)
        rows.append(
            dict(
                case=case_id,
                source=case["source"],
                path=name,
                stage=stage,
                scores=vals,
                components=components,
            )
        )

    add("untreated", "native", dry[START - 128 : START - 128 + n])
    markers = []
    frames = []
    for name, graph in models.items():
        if (
            not aac
            and "/" in name
            and not (name.startswith(case["seed"] + "/") or case["other_unexposed"])
        ):
            continue
        cell = d / name
        cell.mkdir(parents=True, exist_ok=True)
        if aac:
            previous = Path(p89) / "renders" / case["id"] / name
            if previous.is_dir():
                checked_receipt(previous / "complete.json")
                wave, sr = read_sxa(previous / "output.sxa")
                if sr != rate:
                    raise ValueError("AAC sample rate changed")
            else:
                wave, _ = native(binary, graph, input_path, cell, None)
                markers.extend([cell / "output.sxa", cell / "runtime.json"])
        else:
            with tempfile.TemporaryDirectory(dir=cell) as tmp:
                directory = Path(tmp)
                final, report = execute(binary, graph, input_path, directory / "trace", "stages")
                normal, meta = execute(binary, graph, input_path, directory / "normal", None)
                if (
                    meta["dsp_delay_samples"] != 128
                    or meta["sample_rate"] != rate
                    or not meta["finite"]
                    or meta["fusion_ablation"] != "current"
                    or meta["condition_ablation"] != "native"
                    or not np.array_equal(normal, final)
                    or len(normal) != len(ref)
                ):
                    raise ValueError("traced and normal Rust PCM or timeline differs")
                raw = np.asarray(
                    [hop["dsp"][0]["raw_ola"] for hop in report["traces"]], dtype=np.float32
                ).reshape(-1, 1)
                wave = normal[:, None]
                if raw.shape != wave.shape:
                    raise ValueError("raw OLA timeline mismatch")
                if frame_scorer is not None and role == "paired":
                    frames.append(
                        dict(
                            case=case_id,
                            source=case["source"],
                            path=name,
                            scores=frame_scorer(root, case, report),
                        )
                    )
                add(name, "raw", raw[START : START + n])
                np.savez_compressed(cell / "audio.npz", raw=raw, normal=wave)
                markers.append(cell / "audio.npz")
        add(name, "native", wave[START : START + n])
    if frames:
        registered(frames, d / "frame-scores.json")
        markers.append(d / "frame-scores.json")
    registered(rows, d / "scores.json")
    receipt([d / "scores.json", *markers], d / "complete.json")
    return case_id


def assess(root, c, *, treatment="level", comparator="bins", retained=None):
    cases = {r["id"] + "-" + role: r for r in c["probes"] for role in ("paired", "clean")}
    cases.update({r["id"] + "-aac": r for r in c["aac"]})
    rows = []
    for case_id in cases:
        d = root / "renders" / case_id
        checked_receipt(d / "complete.json")
        current = read(d / "scores.json")
        if retained is not None:
            other = retained / "renders" / case_id
            checked_receipt(other / "complete.json")
            prior = read(other / "scores.json")
            dry = [r for r in current if r["path"] == "untreated"]
            if len(dry) != 1 or dry != [r for r in prior if r["path"] == "untreated"]:
                raise ValueError("untreated case or scoring implementation changed")
            rows.extend(r for r in prior if r["path"] != "untreated")
        rows.extend(current)
    counts = {}
    decisions = []
    files = []
    for seed, origin in itertools.product(c["schedules"], c["origins"]):
        a = f"{seed}/{treatment}/{origin}"
        alternate = f"{seed}/{comparator}/{origin}"
        static = f"{seed}/shape/{origin}"
        for cohort, role in [
            ("own", "paired"),
            ("cross", "paired"),
            ("own", "clean"),
            ("cross", "clean"),
            ("recheck", "aac"),
        ]:

            def eligible(r, role=role, cohort=cohort, seed=seed):
                if not r["case"].endswith("-" + role):
                    return False
                case = cases[r["case"]]
                return cohort == "recheck" or (
                    case["seed"] == seed
                    if cohort == "own"
                    else case["seed"] != seed and case["other_unexposed"]
                )

            selected = [r for r in rows if eligible(r)]
            counts[f"{seed}/{cohort}/{role}"] = {
                "sources": len({r["source"] for r in selected}),
                "cases": len({r["case"] for r in selected}),
            }
            for stage in ("native",) if role == "aac" else ("raw", "native"):
                subset = [r for r in selected if r["stage"] == stage]
                comparisons = [
                    (a, static),
                    (a, alternate),
                    (alternate, static),
                    (a, f"{seed}/control/{origin}"),
                    (a, origin),
                ]
                if retained is not None:
                    comparisons.append((a, f"{seed}/bins/{origin}"))
                if stage == "native":
                    comparisons.extend(
                        (a, other) for other in ("untreated", "legacy", "identity_dsp")
                    )
                result = {
                    candidate + "-vs-" + baseline: strict_paired_recordings(
                        subset, candidate, baseline
                    )
                    for candidate, baseline in comparisons
                }
                dest = root / "assessment" / seed / origin / cohort / role / (stage + ".json")
                registered(result, dest)
                files.append(dest)
                if role == "paired" and stage == "native":
                    vals = result[a + "-vs-" + static]
                    checks = {
                        k: bool(
                            not vals[k]["undefined_sources"]
                            and vals[k].get("sources", 0)
                            == counts[f"{seed}/{cohort}/{role}"]["sources"]
                            and (
                                (vals[k]["mean_delta"] < 0)
                                if k in SCREEN[:3]
                                else (vals[k]["mean_delta"] <= 0)
                            )
                        )
                        for k in SCREEN
                    }
                    if retained is not None:
                        placement = result[a + "-vs-" + alternate]["hf_dynamics_error_rms"]
                        checks["placement_level_rms"] = bool(
                            not placement["undefined_sources"]
                            and placement["sources"] == counts[f"{seed}/{cohort}/{role}"]["sources"]
                            and placement["mean_delta"] < 0
                        )
                    decisions.append(dict(seed=seed, origin=origin, cohort=cohort, checks=checks))
    registered(
        dict(
            counts=counts,
            screen=decisions,
            advance=all(all(r["checks"].values()) for r in decisions),
            case_stage_rows=len(rows),
        ),
        root / "decision.json",
    )
    receipt(
        [
            root / "freeze-complete.json",
            root / "inputs.json",
            root / "renders.json",
            root / "decision.json",
            *files,
        ],
        root / "complete.json",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    root = args.output.resolve()
    torch.set_num_threads(1)
    with (root / "review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            checked_receipt(root / "prepared.json")
            checked_receipt(root / "freeze-complete.json")
            c = read(root / "registration.json")
            for local in Path(__file__).resolve().parents[1].rglob("*.py"):
                frozen = (
                    root
                    / "source/training"
                    / local.relative_to(Path(__file__).resolve().parents[1])
                )
                if str(frozen) in c["hashes"] and sha256_file(local) != c["hashes"][str(frozen)]:
                    raise ValueError("review differs from frozen sources")
            graphs = read(root / "frozen.json")
            verify(graphs["hashes"])
            verify(c["hashes"])
            if not (root / "inputs.json").exists():
                fit_review(root, c)
            checked_receipt(root / "inputs.json")
            tasks = [
                (root, c["binary"], graphs["models"], r, role, c["p89"])
                for r in c["probes"]
                for role in ("paired", "clean")
            ]
            tasks.extend(
                (root, c["binary"], graphs["models"], r, "aac", c["p89"]) for r in c["aac"]
            )
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for i, _ in enumerate(pool.map(render, tasks), 1):
                    if i % 16 == 0:
                        print("completed native cases", i, flush=True)
            receipt(
                [
                    root / "renders" / (r["id"] + "-" + role) / "complete.json"
                    for _, _, _, r, role, _ in tasks
                ],
                root / "renders.json",
            )
            assess(root, c)
        except BaseException:
            registered({"traceback": traceback.format_exc()}, root / "review-failure.json")
            raise


if __name__ == "__main__":
    main()
