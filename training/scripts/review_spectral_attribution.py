"""Score the frozen P86 interventions on source-separated TRAIN clips."""

import csv
import itertools
from pathlib import Path

import torch

from evaluation.restoration_evidence import extended_panel, strict_paired_recordings
from evaluation.spectral_update_attribution import TERMS, direct_scores
from models.fused_spectrum import BURN
from models.multires_spectrum import supervised_waves
from models.restoration_head import predict_budget
from scripts.audit_phase_routing import native, scores
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_longform_review import receipt
from scripts.run_phase_temporal_training import fresh
from scripts.run_spectral_attribution import materialize


def wave_scores(wave, target, rates):
    values = scores(wave, target, rates)
    resolutions = []
    for row, a, b, rate in zip(values, wave, target, rates.flatten(), strict=True):
        v2 = extended_panel(a[:, None].numpy(), b[:, None].numpy(), int(rate))
        for k in row.keys() & v2["metrics"].keys():
            if row[k] != v2["metrics"][k]:
                raise ValueError("historical metric changed")
        row.update(v2["metrics"])
        row["hf_signed_power_error"] = row["hf_prediction_power"] - row["hf_reference_power"]
        row["hf_absolute_power_error"] = abs(row["hf_signed_power_error"])
        resolutions.append(v2["resolutions"])
    return values, resolutions


def add_records(records, c, label, i, stage, values):
    specs = c["transfer"][i]
    if len(values) != 2 * len(specs):
        raise ValueError("incomplete paired and identity roles")
    for j, value in enumerate(values):
        row = c["rows"][specs[j % len(specs)]["row_id"]]
        records.append(
            {
                "path": label,
                "stage": stage,
                "case": f"{i}/{j}",
                "source": row["source_checksum"],
                "corpus": row["corpus"],
                "role": "identity" if j >= len(specs) else "paired",
                "scores": value,
            }
        )


def contrasts(c, route):
    for cell, origin in itertools.product(c["fit"], c["origins"]):
        full = f"{cell}/{origin}/full"
        yield full, origin
        yield full, "history/" + origin
        for key in TERMS:
            yield full, f"{cell}/{origin}/omit_{key}"
        if cell.endswith("fresh"):
            yield full, cell.replace("fresh", "repeat") + "/" + origin + "/full"
        if route == "native":
            for control in ("identity_dsp", "untreated", "legacy"):
                yield full, control
    for origin in c["origins"]:
        yield "history/" + origin, origin


def assess(root, c, records):
    with (root / "comparison-means.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "stage",
                "role",
                "corpus",
                "candidate",
                "control",
                "metric",
                "recordings",
                "undefined",
                "candidate_mean",
                "control_mean",
                "delta",
                "lower95",
                "upper95",
            )
        )
        for route, role, corpus in itertools.product(
            ("direct", "raw", "native"), ("paired", "identity"), ("music_library",)
        ):
            subset = [
                r for r in records if (r["stage"], r["role"], r["corpus"]) == (route, role, corpus)
            ]
            results = {}
            for a, b in contrasts(c, route):
                stats = strict_paired_recordings(subset, a, b)
                results[a + "-vs-" + b] = stats
                for k, v in stats.items():
                    writer.writerow(
                        (
                            route,
                            role,
                            corpus,
                            a,
                            b,
                            k,
                            v["sources"],
                            len(v["undefined_sources"]),
                            v.get("candidate_mean"),
                            v.get("control_mean"),
                            v.get("mean_delta"),
                            *v.get("paired_source_bootstrap_95", (None, None)),
                        )
                    )
            registered(results, root / "assessment" / route / role / (corpus + ".json"))
            print("compared", route, role, corpus, flush=True)


@torch.no_grad()
def review(root, c):
    frozen = read(root / "frozen.json")
    verify(frozen["hashes"])
    items = materialize(root, c, "transfer", c["transfer"])
    graphs = {**c["controls"], **{k: e["graph"] for k, e in frozen["endpoints"].items()}}
    all_records = []
    for label in [*graphs, "untreated"]:
        model = None
        if label not in ("legacy", "identity_dsp", "untreated"):
            origin = next(o for o in c["origins"] if o in label.split("/"))
            parent = torch.load(
                c["origins"][origin]["path"], weights_only=False, map_location="cpu"
            )
            model = fresh(parent["kind"], parent["seed"]).eval()
            entry = frozen["endpoints"].get(label)
            state = (
                torch.load(entry["state"], weights_only=False, map_location="cpu")
                if entry
                else parent
            )
            model.load_state_dict(state["model"])
        records, resolutions = [], {}
        for i, (objective, ctx) in enumerate(items):
            b = objective.batch
            region = slice(BURN * 128, b["pcm"].shape[-1] - 128)
            ref = b["clean_wave"][:, region]

            if model is not None:
                pred, _ = predict_budget(model, b, ctx)
                add_records(records, c, label, i, "direct", direct_scores(pred, b))
                raw, target = supervised_waves(pred, b)
                if not torch.equal(ref, target):
                    raise ValueError("raw and native reference mismatch")
                vals, resolutions[f"raw/{i}"] = wave_scores(raw, ref, b["rate"])
                add_records(records, c, label, i, "raw", vals)
            if i in c["native_draws"]:
                if label == "untreated":
                    wave = b["dry"]
                else:
                    directory = root / "native" / label / str(i)
                    wave, check = native(
                        Path(c["binary"]),
                        Path(graphs[label]),
                        b,
                        directory,
                        False,
                        trace_roles=(0, 5) if i == 0 else (),
                    )
                    if i == 0:
                        registered(check, directory / "correspondence.json")
                        if not check["passed"]:
                            raise ValueError("native trace mismatch")
                vals, resolutions[f"native/{i}"] = wave_scores(wave[:, region], ref, b["rate"])
                add_records(records, c, label, i, "native", vals)
        registered(records, root / "scores" / label / "records.json")
        registered(resolutions, root / "scores" / label / "resolutions.json")
        all_records.extend(records)
        print("scored", label, flush=True)
    assess(root, c, all_records)
    verify(frozen["hashes"])
    verify(c["hashes"])
    receipt(
        [
            p
            for p in root.rglob("*")
            if p.is_file() and p.suffix not in (".log", ".pyc") and "__pycache__" not in p.parts
        ],
        root / "complete.json",
    )
