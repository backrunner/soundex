"""P101 follow-up: a reference-assisted direct oracle at native bin resolution."""

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from evaluation.rendered_patch import (
    HOPS,
    PRIMARY,
    alternatives,
    direct_rms,
    linear,
    native_arrays,
    player,
)
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.rust_bridge import read_sxa, write_sxa
from models.fused_spectrum import BURN
from scripts.audit_crossover_attribution import replay
from scripts.audit_rendered_patch import raw_wave
from scripts.review_hf_level_change import START, scores
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import POLICY
from scripts.run_longform_review import checked_receipt, receipt


def register(root):
    checked_receipt(root / "complete.json")
    dest = root / "resolution"
    dest.mkdir(exist_ok=True)
    source = Path(__file__)
    frozen = dest / source.name
    if not frozen.exists():
        frozen.write_bytes(source.read_bytes())
    if sha256_file(frozen) != sha256_file(source):
        raise ValueError("source changed after registration")
    registered(
        dict(
            primary=str(root / "complete.json"),
            hashes={
                str(p): sha256_file(p)
                for p in (root / "complete.json", root / "registration.json", frozen)
            },
            method="After the P101 primary decision, test whether its four rectangles hid a finer achievable restoration signal. Use every original P101 case and both roles. At each time and physical frequency choose F/O or F/O/R by minimum squared distance to clean original linear magnitude, summed over eligible compressed channels. Tie order F then O then R. Use one action across stereo channels, reroute only the role's own native eligible bins, and use exactly the same paired-derived decisions on the clean role. Include compressed-only support. Score the actual rendered outputs and raw model OLA under protocol v2. Compare the paired-derived F/O/R action map with an additional map that emits O wherever it would otherwise emit R, leaving all other choices identical. Full active native HF magnitude error partition into weight<1 and weight=1. A finer direct oracle is a witness to achievable output and an exact bound only for its direct magnitude family. A positive rendered study witness requires all three compressed error means lower and both clean error means no higher than P97 in every cross cell. Report the distinct reversal effect versus best F/O and same-map O. No changes to the primary decision.",
        ),
        dest / "registration.json",
    )


def fine_maps(obs, pred, patch, ref):
    observed = obs[:, :, 0]
    predicted = pred[:, :, 0]
    target = linear(ref[:, :, 0])
    options = alternatives(obs, pred)
    errors = np.stack(
        [
            np.sum(np.where(patch >= 0, (linear(db) - target) ** 2, 0), axis=1)
            for db in (predicted, observed, options["R"])
        ]
    )
    full = errors.argmin(0)
    return {"fine": full, "fine_fo": errors[:2].argmin(0), "same_mask": np.minimum(full, 1)}


def resolve(task):
    root, binary, t = task
    torch.set_num_threads(1)
    key = Path(t["seed"]) / t["origin"] / t["cohort"] / t["case"]
    dest = root / "resolution/cases" / key
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "complete.json").exists():
        checked_receipt(dest / "complete.json")
        return dest / "complete.json"
    baseline = read(root / "cases" / key / "results.json")
    inp, sr = read_sxa(t["input"])
    clean, rate = read_sxa(t["ref"])
    if sr != rate or inp.shape != clean.shape:
        raise ValueError("unaligned inputs")
    target = clean[START - 128 : (HOPS - 2) * 128]
    sl = slice(START, (HOPS - 1) * 128)
    rows = []
    direct = {}
    support = {}
    with tempfile.TemporaryDirectory() as directory:
        d = Path(directory)
        roles = {}
        for role, pcm in (("clean", clean), ("paired", inp)):
            p = d / (role + ".sxa")
            write_sxa(p, pcm[: HOPS * 128], rate)
            _, trace = replay(binary, t["graph"], p, "current", "stages")
            obs, pred, patch = native_arrays(trace)
            active = np.array([[v["active"] for v in h["dsp"]] for h in trace["traces"]])
            roles[role] = (p, obs, pred, patch)
            if role == "paired":
                ref = roles["clean"][1]
                maps = fine_maps(obs, pred, patch, ref)
                hi = np.arange(129) * rate >= 8000 * 256
                scale = np.full(129, 2.0 / (256 * 96))
                scale[-1] = scale[0] = 1.0 / (256 * 96)
                error = (linear(pred[:, :, 0]) - linear(ref[:, :, 0])) ** 2 * scale
                mask = active[..., None] & hi
                for name, m in (
                    ("editable", patch >= 0),
                    ("fully_generated", mask & (patch < 0)),
                    ("inactive", ~active[..., None] & hi),
                ):
                    support[name] = float(np.mean(np.where(m, error, 0).sum(-1)[BURN:-1]))
                support["actions"] = [
                    int(((maps["fine"][:, None] == a) & (patch >= 0)).sum()) for a in (0, 1, 2)
                ]
            del trace
        for role, (p, obs, pred, patch) in roles.items():
            direct[role] = {}
            opts = alternatives(obs, pred)
            for label, action in maps.items():
                tape = pred.copy()
                for i, name in ((1, "O"), (2, "R")):
                    np.copyto(
                        tape[:, :, 0], opts[name], where=(patch >= 0) & (action[:, None, :] == i)
                    )
                mag = direct_rms(tape, ref, patch)
                direct[role][label] = mag
                graph = d / "spectrum.onnx"
                graph.write_bytes(player(tape))
                native, _ = replay(binary, str(graph), p, POLICY, None)
                _, trace = replay(binary, str(graph), p, "current", "stages")
                for stage, w in (("native", native), ("raw", raw_wave(trace))):
                    rows.append(
                        dict(
                            role=role,
                            stage=stage,
                            path=label,
                            scores=scores(w[sl], target, rate)[0],
                        )
                    )
                del trace
        coarse = baseline["grid"][baseline["choices"]["direct"]]["paired"]["direct_magnitude_rms"]
        if (
            direct["paired"]["fine"] > coarse + 1e-16
            or direct["paired"]["fine"] > direct["paired"]["fine_fo"] + 1e-16
        ):
            raise ValueError("fine oracle failed nested direct bound")
    f = dest / "scores.json"
    registered(dict(task=t, rows=rows, support=support, direct=direct), f)
    receipt([f], dest / "complete.json")
    return dest / "complete.json"


def assess(root, reg, marks):
    allrows = []
    groups = {}
    for p in marks:
        d = read(p.parent / "scores.json")
        t = d["task"]
        key = Path(t["seed"]) / t["origin"] / t["cohort"] / t["case"]
        b = read(root / "cases" / key / "results.json")
        native = [
            *d["rows"],
            *(
                x
                for x in b["detail"]
                if x["path"] in ("follow", "joint_clean", "identity", "untreated")
            ),
        ]
        records = []
        for v in native:
            records.append(
                dict(
                    case=t["case"],
                    source=t["source"],
                    path="/".join([v["path"], v["role"], v["stage"]]),
                    scores=v["scores"],
                )
            )
        for role in ("paired", "clean"):
            for arm, value in {
                **d["direct"][role],
                "follow": b["grid"]["FFFF"][role]["direct_magnitude_rms"],
                "coarse": b["grid"][b["choices"]["direct"]][role]["direct_magnitude_rms"],
            }.items():
                records.append(
                    dict(
                        case=t["case"],
                        source=t["source"],
                        path=arm + "/" + role + "/direct",
                        scores={"direct_magnitude_rms": value},
                    )
                )
        groups.setdefault((t["seed"], t["origin"], t["cohort"]), []).extend(records)
        allrows.append(dict(task=t, support=d["support"]))
    files = []
    cells = []
    for (s, o, co), rows in groups.items():
        out = {}
        for role in ("paired", "clean"):
            for stage in ("direct", "native", "raw"):
                others = (
                    ["follow", "coarse", "fine_fo", "same_mask"]
                    if stage == "direct"
                    else ["follow", "joint_clean", "fine_fo", "same_mask", "identity"]
                    + (["untreated"] if stage == "native" else [])
                )
                suffix = "/" + role + "/" + stage
                for b in others:
                    out["fine-vs-" + b + suffix] = strict_paired_recordings(
                        rows, "fine" + suffix, b + suffix
                    )
                out["fine_fo-vs-follow" + suffix] = strict_paired_recordings(
                    rows, "fine_fo" + suffix, "follow" + suffix
                )
        checks = list(out["fine-vs-follow/paired/native"][k]["mean_delta"] < 0 for k in PRIMARY)
        checks.extend(
            out["fine-vs-follow/clean/native"][k]["mean_delta"] <= 0
            for k in (PRIMARY[0], "full_pcm_error_rms")
        )
        cells.append(dict(seed=s, origin=o, cohort=co, checks=checks, passed=all(checks)))
        f = root / "resolution/summary" / s / o / (co + ".json")
        f.parent.mkdir(parents=True, exist_ok=True)
        registered(out, f)
        files.append(f)
    dest = root / "resolution"
    registered(cells, dest / "decision.json")
    registered(allrows, dest / "support.json")
    receipt(marks, dest / "cases-complete.json")
    receipt(
        [
            *files,
            dest / "registration.json",
            dest / "decision.json",
            dest / "support.json",
            dest / "cases-complete.json",
            root / "complete.json",
        ],
        dest / "complete.json",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("register", "score"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    root = a.output.resolve()
    if a.mode == "register":
        return register(root)
    dest = root / "resolution"
    cfg = read(dest / "registration.json")
    verify(cfg["hashes"])
    if Path(__file__).resolve().parent != dest:
        raise ValueError("run the registered follow-up")
    reg = read(root / "registration.json")
    verify(reg["hashes"])
    with ProcessPoolExecutor(a.workers) as pool:
        marks = list(pool.map(resolve, [(root, reg["binary"], t) for t in reg["tasks"]]))
    if len(marks) != len(reg["tasks"]) or len(marks) != len(set(marks)):
        raise ValueError("incomplete panel")
    assess(root, reg, marks)


if __name__ == "__main__":
    main()
