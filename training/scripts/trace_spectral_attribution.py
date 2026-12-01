"""Locate P86 raw-to-native power changes using the six ordered P66 Rust stages."""

import argparse
import gzip
import shutil
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch

from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.rust_bridge import read_sxa
from models.fused_spectrum import BURN
from scripts.audit_phase_transport import STAGES, execute, target_for
from scripts.review_spectral_attribution import wave_scores
from scripts.run_consistency_followup import read, registered
from scripts.run_longform_review import checked_receipt, receipt


def run(root, out, plan):
    c = read(root / "registration.json")
    records = []
    for label, graph in plan["models"].items():
        for draw in c["native_draws"]:
            for role, spec in enumerate(c["transfer"][draw]):
                row = c["rows"][spec["row_id"]]
                sample = {"spec": spec, "row": row}
                previous = root / "native" / label / str(draw) / str(role)
                input_path = previous / "input.sxa"
                pcm, rate = read_sxa(input_path)
                clean, target = target_for(sample, len(pcm), rate)
                clean_input, clean_rate = read_sxa(previous.parent / str(role + 5) / "input.sxa")
                if clean_rate != rate or not np.array_equal(clean, clean_input[:, 0]):
                    raise ValueError("identity input and source reference differ")
                directory = out / "traces" / label / str(draw) / str(role)
                directory.mkdir(parents=True)
                with tempfile.TemporaryDirectory() as temp:
                    scratch = Path(temp) / "trace"
                    final, report = execute(Path(c["binary"]), graph, input_path, scratch, "stages")
                    if sha256_file(scratch / "output.sxa") != sha256_file(previous / "output.sxa"):
                        raise ValueError("stage collection changed final PCM")
                    with (
                        (scratch / "runtime.json").open("rb") as src,
                        gzip.open(directory / "runtime.json.gz", "wb", compresslevel=1) as dest,
                    ):
                        shutil.copyfileobj(src, dest)
                waves = {
                    k: np.asarray(
                        [h["dsp"][0][k] for h in report["traces"]], dtype=np.float32
                    ).reshape(-1)
                    for k in STAGES[:-1]
                }
                waves["native"] = final
                if any(w.shape != target.shape or not np.isfinite(w).all() for w in waves.values()):
                    raise ValueError("invalid stage geometry or PCM")
                region = slice(BURN * 128, len(target) - 128)
                measured, resolutions = wave_scores(
                    torch.from_numpy(np.stack([waves[k][region] for k in STAGES])),
                    torch.from_numpy(np.stack([target[region]] * len(STAGES))),
                    torch.full((len(STAGES), 1), rate),
                )
                records.extend(
                    {
                        "path": label,
                        "stage": k,
                        "source": row["source_checksum"],
                        "case": f"{draw}/{role}",
                        "scores": score,
                    }
                    for k, score in zip(STAGES, measured, strict=True)
                )
                registered(
                    dict(zip(STAGES, resolutions, strict=True)), directory / "resolutions.json"
                )
        print("traced", label, flush=True)
    registered(records, out / "cases.json")
    for stage in STAGES:
        rows = [r for r in records if r["stage"] == stage]
        comparisons = {
            label: strict_paired_recordings(rows, label, origin)
            for label in plan["models"]
            for origin in c["origins"]
            if origin in label.split("/") and label != origin
        }
        registered(comparisons, out / "comparisons" / (stage + ".json"))
    receipt(
        [root / "complete.json", *(p for p in out.rglob("*") if p.is_file())], out / "complete.json"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.input.resolve(), args.output.resolve()
    torch.set_num_threads(1)
    checked_receipt(root / "complete.json")
    c = read(root / "registration.json")
    frozen = read(root / "frozen.json")
    out.mkdir(parents=True, exist_ok=False)
    graphs = {k: v for k, v in c["controls"].items() if k in c["origins"]}
    graphs.update(
        {
            k: v["graph"]
            for k, v in frozen["endpoints"].items()
            if k.startswith("history/") or k.endswith("/full")
        }
    )
    plan = {
        "input": str(root),
        "models": graphs,
        "stages": STAGES,
        "scope": "Post-hoc six-stage localization after P86 on every registered native compressed crop for the two parents, two history-only controls and all eight full steps. Require exact byte reproduction of all 120 frozen outputs. Compare signed power, magnitude and strict v2 spectra, pair by recording, retain all cases and source references. Ordered shadow syntheses do not assign unique causal shares. Identity omission and 32-step stage attribution are outside this check.",
    }
    registered(plan, out / "registration.json")
    shutil.copyfile(__file__, out / "review.py")
    try:
        run(root, out, plan)
    except BaseException:
        registered({"traceback": traceback.format_exc()}, out / "failure.json")
        raise


if __name__ == "__main__":
    main()
