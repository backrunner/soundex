"""Protocol-v2 native endpoint review for the P96 matched clean-fidelity study."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from evaluation.band_attribution import spectral_error_components
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.rust_bridge import read_sxa
from scripts.audit_crossover_attribution import METRICS, replay
from scripts.review_editable_change import eligible
from scripts.review_hf_level_change import START, scores
from scripts.review_window_factorial import COHORTS
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import CLEAN_METRICS, POLICY
from scripts.run_longform_review import checked_receipt, receipt


def render(task):
    root, binary, p94, localized, models, identity, case, role = task
    torch.set_num_threads(1)
    aac = role == "aac"
    name = case["id"] + "-" + role
    d = root / "review" / name
    d.mkdir(parents=True, exist_ok=True)
    marker = d / "complete.json"
    if marker.is_file():
        checked_receipt(marker)
        return marker
    source = Path(case["input"]) if aac else p94 / "inputs" / case["id"] / (role + ".sxa")
    ref = Path(case["ref"]) if aac else source.with_name("clean.sxa")
    pcm, rate = read_sxa(source)
    target, sr = read_sxa(ref)
    if rate != sr or rate != case["rate"] or pcm.shape != target.shape:
        raise ValueError("unaligned paired source or rate")
    n = 10 * rate if aac else len(pcm) - START - 128
    original = target[START - 128 : START - 128 + n]
    dry = pcm[START - 128 : START - 128 + n]
    rows = []

    def add(path, wave):
        if wave.shape != original.shape:
            raise ValueError("changed physical-channel or crop timeline")
        metrics = scores(wave, original, rate)[0]
        metrics["intervention_hf_power"] = spectral_error_components(wave, dry, rate)[
            "hf8k_error_power"
        ]
        rows.append(dict(case=name, source=case["source"], path=path, scores=metrics))

    add("untreated", dry)
    for policy in ("current", POLICY):
        native, _ = replay(binary, identity, source, policy, None)
        add("identity/" + policy, native[START : START + n])
    old = localized / "cases" / name
    checked_receipt(old / "complete.json")
    rows.extend(
        r
        for r in read(old / "case.json")
        if "/output_joint/" in r["path"] and r["path"].split("/")[-1] in ("current", POLICY)
    )
    for key, graph in models.items():
        seed, arm, origin = key.split("/")
        if not aac and seed != case["seed"] and not case["other_unexposed"]:
            continue
        current, meta = replay(binary, graph, source, "current", "stages" if not aac else None)
        add(key + "/current", current[START : START + n])
        localized_pcm, _ = replay(binary, graph, source, POLICY, None)
        add(key + "/" + POLICY, localized_pcm[START : START + n])
        if not aac:
            raw = np.array(
                [h["dsp"][0]["raw_ola"] for h in meta["traces"]], dtype=np.float32
            ).reshape(-1, 1)
            add(key + "/raw", raw[START : START + n])
            if arm == "hf_control":
                parent = f"{seed}/output_joint/{origin}"
                with np.load(p94 / "renders" / name / parent / "audio.npz") as v:
                    add(parent + "/raw", v["raw"][START : START + n])
    path = d / "case.json"
    registered(rows, path)
    receipt([path], marker)
    return marker


def comparisons(seed, origin, role):
    def label(arm, mode):
        return f"{seed}/{arm}/{origin}/{mode}"

    cand = label("hf_clean", POLICY)
    ctrl = label("hf_control", POLICY)
    parent = label("output_joint", POLICY)
    current = label("output_joint", "current")
    pairs = {
        "matched": (cand, ctrl),
        "frozen-current": (cand, current),
        "frozen-hf": (cand, parent),
        "control-frozen-hf": (ctrl, parent),
        "untreated": (cand, "untreated"),
        "identity": (cand, "identity/" + POLICY),
        "policy": (cand, label("hf_clean", "current")),
        "matched-current": (label("hf_clean", "current"), label("hf_control", "current")),
    }
    if role != "aac":
        pairs["matched-raw"] = (label("hf_clean", "raw"), label("hf_control", "raw"))
        pairs["frozen-raw"] = (label("hf_clean", "raw"), label("output_joint", "raw"))
    return pairs


def assess(root, c, cases, markers):
    files = []
    rows = [r for marker in markers for r in read(marker.parent / "case.json")]
    screen = []
    for seed, origin, (cohort, role) in itertools.product(c["schedules"], c["origins"], COHORTS):
        group = [r for r in rows if eligible(r, cases, seed, cohort, role)]
        count = len({r["source"] for r in group})
        pairs = comparisons(seed, origin, role)
        cell = {k: strict_paired_recordings(group, *paths) for k, paths in pairs.items()}
        file = root / "assessment" / seed / origin / cohort / (role + ".json")
        file.parent.mkdir(parents=True, exist_ok=True)
        registered(cell, file)
        files.append(file)
        if role == "aac":
            continue
        for contrast in ("frozen-current", "matched"):
            checks = {}
            for i, metric in enumerate(METRICS if role == "paired" else CLEAN_METRICS):
                result = cell[contrast][metric]
                strict = (contrast == "matched" and role == "clean") or (
                    contrast == "frozen-current" and role == "paired" and i > 0
                )
                checks[metric] = bool(
                    result["sources"] == count
                    and not result["undefined_sources"]
                    and (result["mean_delta"] < 0 if strict else result["mean_delta"] <= 0)
                )
            screen.append(
                dict(
                    seed=seed,
                    origin=origin,
                    cohort=cohort,
                    role=role,
                    contrast=contrast,
                    checks=checks,
                )
            )
    if len(screen) != 32 or len(markers) != 176:
        raise ValueError("incomplete evaluation panel")
    registered(
        dict(
            pass_all=all(all(r["checks"].values()) for r in screen),
            screen=screen,
            cases=len(markers),
            score_paths=len(rows),
        ),
        root / "decision.json",
    )
    receipt([*markers], root / "review-cases.json")
    receipt(
        [
            *files,
            root / "decision.json",
            root / "review-cases.json",
            root / "review-source.json",
            root / "freeze-complete.json",
            *(root / f"endpoint-{s}-complete.json" for s in c["schedules"]),
        ],
        root / "complete.json",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--register", action="store_true")
    a = p.parse_args()
    root = a.output.resolve()
    c = read(root / "registration.json")
    script = Path(__file__).resolve()
    if a.register:
        dest = root / "review-source" / script.name
        dest.parent.mkdir(exist_ok=True)
        if dest.exists() and dest.read_bytes() != script.read_bytes():
            raise ValueError("immutable registered review source changed")
        if not dest.exists():
            dest.write_bytes(script.read_bytes())
        registered(
            dict(
                files={
                    str(dest): sha256_file(dest),
                    str(root / "registration.json"): sha256_file(root / "registration.json"),
                }
            ),
            root / "review-source.json",
        )
        return
    checked_receipt(root / "review-source.json")
    if script.parent != root / "review-source":
        raise ValueError("use frozen review source")
    checked_receipt(root / "freeze-complete.json")
    for s in c["schedules"]:
        checked_receipt(root / f"endpoint-{s}-complete.json")
    verify(c["hashes"])
    frozen = read(root / "frozen.json")
    verify(frozen["hashes"])
    tasks = []
    cases = {}
    for role, group in (("paired", c["probes"]), ("clean", c["probes"]), ("aac", c["aac"])):
        for case in group:
            cases[case["id"] + "-" + role] = case
            tasks.append(
                (
                    root,
                    c["binary"],
                    Path(c["p94"]),
                    Path(c["localized"]),
                    frozen["models"],
                    c["control_graphs"]["identity_dsp"],
                    case,
                    role,
                )
            )
    with ProcessPoolExecutor(a.workers) as pool:
        markers = []
        for i, m in enumerate(pool.map(render, tasks), 1):
            markers.append(m)
            if i % 32 == 0:
                print("completed native cases", i, flush=True)
    assess(root, c, cases, markers)


if __name__ == "__main__":
    main()
