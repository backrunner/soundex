"""Register isolated P102 source draws and reconstruct exact native training proposals."""

import argparse
import itertools
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from data.causal_study import load_sources
from evaluation.longform_review import aliases, digest, history_files
from evaluation.rendered_patch import HOPS
from evaluation.reporting import sha256_file
from evaluation.rust_bridge import write_sxa
from evaluation.trainability_audit import assert_reserved_isolation
from models.bin_action import predictors
from models.fused_spectrum import BURN
from models.shared_support_probe import amplitude_from_db, eligibility
from scripts.audit_crossover_attribution import replay
from scripts.audit_fused_spectrum import snapshot
from scripts.run_anchored_pilot import verify
from scripts.run_band_training import jsonl
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import POLICY
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import closure
from scripts.run_signed_correction import inventory
from scripts.run_spectral_attribution import catalogs
from scripts.summarize_guarded_transfer import coverage, unique_seconds


def balanced(available):
    """Round robin across eligible recordings before taking another of their crops."""
    result = []
    for corpus, count in (("music_library", 320), ("speech_library", 80)):
        groups = defaultdict(list)
        for slot in available:
            if slot["row"]["corpus"] == corpus:
                groups[slot["row"]["source_checksum"]].append(slot)
        ordered = [
            sorted(values, key=lambda x: digest([102, x["slot"]]))
            for _, values in sorted(groups.items())
        ]
        spread = [v for layer in itertools.zip_longest(*ordered) for v in layer if v is not None]
        if len(spread) < count:
            raise ValueError(f"insufficient alias-isolated {corpus} windows")
        result.extend(spread[:count])
    return sorted(result, key=lambda v: v["slot"])


def prepare(root, prior):
    checked_receipt(prior / "evidence-complete.json")
    prev = read(prior / "registration.json")
    p100 = Path(prev["prior"])
    p97 = Path(read(p100 / "registration.json")["p97"])
    p96 = Path(prev["p96"])
    c = read(p96 / "registration.json")
    repo = Path(c["repository"])
    if not inventory(c):
        raise ValueError("reserved evaluation catalog inventory drift")
    rows, manifest_hashes = load_sources(list(map(Path, c["manifests"])))
    histories = sorted(
        set(history_files(repo / "data")) | set((repo / "data/catalogs").glob("*.jsonl"))
    )
    verify({str(p): c["hashes"][str(p)] for p in histories})
    universe = {
        frozenset(aliases(v)): v
        for v in [*rows.values(), *(v for f in histories for v in jsonl(f))]
    }
    reserved = [v for p in catalogs(repo) for v in jsonl(p)]
    panel = {t["source"] for t in prev["tasks"]}
    reserved += [{"source_checksum": k} for k in panel]
    blocked = closure(set().union(*(aliases(v) for v in reserved)), universe)
    root.mkdir(parents=True, exist_ok=False)
    snapshot(root)
    tasks = []
    cover = {}
    hashes = dict(manifest_hashes)
    for s, bank in c["schedules"].items():
        available = []
        for i, b in enumerate(bank):
            for j, spec in enumerate(b):
                row = rows[spec["row_id"]]
                if not aliases(row) & blocked and row["length_samples"] - spec["start"] >= 32768:
                    available.append(dict(slot=f"{i:03d}-{j}", spec=spec, row=row))
        selected = balanced(available)
        assert_reserved_isolation([x["row"] for x in selected], universe.values(), reserved)
        cover[s] = coverage([dict(samples={"both": selected})], "both")
        # The final native hop is excluded from both paired and clean labels.
        cover[s]["unique_direct_analysis_support_seconds"] = unique_seconds(
            selected, BURN - 1, HOPS - 1
        )
        for x in selected:
            row = x["row"]
            paths = {}
            for name, k in (("input", "degraded"), ("ref", "clean")):
                p = Path(row["_root"]) / row[k + "_path"]
                hashes[str(p)] = row[k + "_checksum"]
                paths[name] = str(p)
            tasks.append(
                dict(
                    **paths,
                    seed=s,
                    slot=x["slot"],
                    source=row["source_checksum"],
                    spec=x["spec"],
                    codec=row["codec_id"],
                    view=row["channel_role"],
                    rate=row["sample_rate"],
                )
            )
    if len(tasks) != 800 or panel & {t["source"] for t in tasks}:
        raise ValueError("fit/evaluation membership changed")
    files = [
        prior / "evidence-complete.json",
        prior / "registration.json",
        p97 / "frozen.json",
        p96 / "registration.json",
        Path(prev["binary"]),
        *histories,
    ]
    graphs = {
        s: {o: str(p97 / "graphs" / s / "spectral" / o / "diagnostic.onnx") for o in c["origins"]}
        for s in c["schedules"]
    }
    files.extend(Path(p) for v in graphs.values() for p in v.values())
    files.extend(p for p in (root / "source").rglob("*") if p.is_file())
    hashes.update({str(p): sha256_file(p) for p in files})
    verify(hashes)
    registered(
        dict(
            prior=str(prior),
            p100=str(p100),
            p96=str(p96),
            graphs=graphs,
            binary=prev["binary"],
            fit=tasks,
            evaluation=prev["tasks"],
            coverage=cover,
            panel_sources=sorted(panel),
            hashes=hashes,
            question="Does a causal per-channel three-action predictor capture the P101 native benefit beyond an independently fitted two-action predictor, P97, and converting its reverse choices to observe?",
            design="Equal 17-32-16-1 SiLU MLPs, one estimate of original linear magnitude residual divided by local amplitude scale q. Seventeen current/previous-bin input features and exact frozen P97 proposal; independent physical channels, tie order follow, observe, reverse. Weighted squared residual target equivalent up to a constant to a weighted normalized pairwise cost-margin regression. Two choices have weight |F-O|q and three have |F-R|q, in calibrated PCM power, normalized by the fit mean. Clean and compressed roles have the same source exposure and their own actual editable masks. No generator optimization. Verify direct gradients and reference behavior, actual graph decisions/phase/state; score clean roles using their own causal input.",
            budget="Global exclusion of all 61 P101 recheck recordings, reserved catalogs and connected aliases from both new head fits. For each schedule use 320 music and 80 speech existing 256-hop slots with identical corresponding clean inputs, deterministic source round robin. Native full-support labels with true warmup and hops 89:255, no role label at inference. Train each arm on every eligible movable bin for 16 full shuffled passes, batches 4096, AdamW 0.001 cosine to 0.0001, decay 0.0001, gradient norm 1, shared initialization and permutation seed 102. No checkpoint selection. Four matched cells two schedules/two frozen origins. No fit data from P101 oracle maps.",
            gate="In EACH cross cell: three-action direct paired magnitude RMS lower than two, same-mask and P97; final localized paired magnitude strictly lower, shape-change power and attack RMS no higher than all three controls; clean native HF magnitude and full PCM no higher than both two and P97. Separately report repeated-current history ablation, P100 and untreated/identity; report matched compute and opportunity fraction as absolute learned-vs-two reduction over P101 derived fine-vs-fine_fo delta on identical mono clips. Actual raw/native protocol v2, all four frozen endpoints, each recording equally weighted and 2,000 seed-71 paired bootstraps. Stereo AAC independent-channel choices differ from P101 common map. Exposed development, no listening or promotion.",
            timing="After freezing graph hashes, paced serialized full stereo AAC first input at both rates, both primary arms and all 4 cells, 16 runs. Count > or equal to 5ms, hop deadlines and paced finish lateness including startup. Report fixed 256-frame latency separately.",
        ),
        root / "registration.json",
    )


def trace_arrays(binary, graph, path):
    _, report = replay(binary, graph, path, POLICY, "trace")
    t = report["traces"]
    ch = report["channels"]
    obs, pred = [
        torch.from_numpy(np.asarray([h[k] for h in t], np.float32).reshape(len(t) * ch, 2, 1, 129))
        for k in ("features", "prediction")
    ]
    cond = torch.tensor([h["condition"] for h in t], dtype=torch.float32).reshape(len(t) * ch, 1, 3)
    return obs, pred, cond


def bank_case(args):
    root, binary, graphs, t = args
    out = root / "bank" / t["seed"] / t["slot"]
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "complete.json"
    if marker.exists():
        checked_receipt(marker)
        return marker
    torch.set_num_threads(1)
    files = []
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for role, key in (("clean", "ref"), ("paired", "input")):
            pcm, rate = sf.read(
                t[key], start=t["spec"]["start"], frames=32768, always_2d=True, dtype="float32"
            )
            if rate != t["rate"] or pcm.shape != (32768, 1):
                raise ValueError("incomplete aligned fit crop")
            write_sxa(d / (role + ".sxa"), pcm * 10 ** (t["spec"]["gain_db"] / 20), rate)
        for o, graph in graphs.items():
            arrays = {}
            positions = {}
            for role in ("clean", "paired"):
                obs, pred, cond = trace_arrays(binary, graph, d / (role + ".sxa"))
                db = obs[:, 0]
                previous = torch.cat((db[:1], db[:-1]))
                x, f, v, q = predictors(obs, pred, previous, cond)
                if role == "clean":
                    reference = amplitude_from_db(db.double())
                y = reference - amplitude_from_db(db.double())
                mask = eligibility(cond)
                mask[:BURN] = False
                mask[-1] = False
                positions[role] = mask
                ix = mask & (f != 0)
                cal = torch.full_like(f, 2 / (256 * 96))
                cal[..., -1] = 1 / (256 * 96)
                values = torch.stack((f / q, v / q, y / q, q * q * cal), -1)
                arrays[role + "_x"] = x[ix].numpy()
                arrays[role + "_data"] = values[ix].numpy()
                arrays[role + "_counts"] = np.array([mask.sum().item(), ix.sum().item()])
            arrays["paired_only"] = np.array(
                (positions["paired"] & ~positions["clean"]).sum().item()
            )
            p = out / (o + ".npz")
            np.savez(p, **arrays)
            files.append(p)
    receipt(files, marker)
    return marker


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "bank"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prior", type=Path)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    root = a.output.resolve()
    if a.mode == "prepare":
        return prepare(root, a.prior.resolve())
    reg = read(root / "registration.json")
    verify(reg["hashes"])
    if Path(__file__).resolve().parents[1] != root / "source/training":
        raise ValueError("use frozen bank source")
    with ProcessPoolExecutor(a.workers) as pool:
        files = []
        for f in pool.map(
            bank_case, [(root, reg["binary"], reg["graphs"][t["seed"]], t) for t in reg["fit"]]
        ):
            files.append(f)
            if len(files) % 100 == 0:
                print("completed", len(files), flush=True)
    if len(files) != 800 or len(set(files)) != 800:
        raise ValueError("incomplete training bank")
    receipt(files, root / "bank-complete.json")


if __name__ == "__main__":
    main()
