"""P87 final-output sensitivity of fixed checkpoints to phase crossover."""

import argparse
import shutil
import subprocess
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from evaluation.adapter_runtime import environment
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.rust_bridge import read_sxa
from models.fused_spectrum import BURN
from scripts.review_endpoint_transport import wave_metrics
from scripts.run_consistency_followup import read, registered
from scripts.run_continuation_factorial import effects
from scripts.run_longform_review import CODECS, checked_receipt, receipt


def render(task):
    out, plan, case = task
    torch.set_num_threads(1)
    directory = out / "renders" / case["id"]
    target, rate = read_sxa(Path(case["ref"]))
    if rate != case["rate"]:
        raise ValueError("registered reference rate drift")
    env = {**environment(), "SOUNDEX_DIAGNOSTIC_FUSION": "magnitude-only"}
    rows = []
    for label, graph in plan["models"].items():
        cell = directory / label
        cell.mkdir(parents=True, exist_ok=False)
        output = cell / "output.sxa"
        report = cell / "runtime.json"
        result = subprocess.run(
            [plan["binary"], graph, case["input"], str(output), str(report), "1"],
            env=env,
            capture_output=True,
            text=True,
        )
        (cell / "stderr.txt").write_text(result.stderr)
        result.check_returncode()
        wave, actual = read_sxa(output)
        meta = read(report)
        if (
            wave.shape != target.shape
            or actual != rate
            or not meta["finite"]
            or meta["fusion_ablation"] != "magnitude-only"
            or meta["condition_ablation"] != "native"
            or meta["dsp_delay_samples"] != 128
        ):
            raise ValueError("native ablation or timeline mismatch")
        start = BURN * 128
        values, resolutions = wave_metrics(
            wave[start : start + 10 * rate], target[start - 128 : start - 128 + 10 * rate], rate
        )
        rows.append(
            {
                "case": case["id"],
                "source": case["source"],
                "role": case["role"],
                "path": label,
                "scores": values,
            }
        )
        registered(resolutions, cell / "resolutions.json")
    registered(rows, directory / "records.json")
    receipt([p for p in directory.rglob("*") if p.is_file()], directory / "complete.json")
    return case["id"]


def assess(out, root, plan):
    checked_receipt(root / "complete.json")
    cases = plan["cases"]
    groups = {"current": [], "direct_phase": []}
    for case in cases:
        previous = root / "renders" / case["id"]
        directory = out / "renders" / case["id"]
        checked_receipt(previous / "complete.json")
        checked_receipt(directory / "complete.json")
        groups["current"].extend(
            r
            for r in read(previous / "records.json")
            if r["stage"] == "long" and r["path"] in plan["models"]
        )
        groups["direct_phase"].extend(read(directory / "records.json"))
    for role in ("paired", "identity"):
        rows = {k: [r for r in v if r["role"] == role] for k, v in groups.items()}
        result = {}
        for label in plan["models"]:
            both = [
                {**r, "path": k}
                for k, records in rows.items()
                for r in records
                if r["path"] == label
            ]
            result[label + "/within"] = strict_paired_recordings(both, "direct_phase", "current")
            if label.startswith("32/"):
                origin = label.split("/")[-1]
                both = [
                    r for k, records in rows.items() for r in effects(records, label, origin, k)
                ]
                result[label + "/interaction"] = strict_paired_recordings(
                    both, "direct_phase", "current"
                )
                result[label + "/vs_parent_direct_phase"] = strict_paired_recordings(
                    rows["direct_phase"], label, origin
                )
        registered(result, out / "assessment" / (role + ".json"))
    receipt(
        [root / "complete.json", *(p for p in out.rglob("*") if p.is_file())], out / "complete.json"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("render", "assess"))
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    root, out = args.input.resolve(), args.output.resolve()
    if args.mode == "render":
        checked_receipt(root / "registered.json")
        checked_receipt(root / "pairs.json")
        c = read(root / "registration.json")
        out.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(__file__, out / "executed.py")
        plan = {
            "input": str(root),
            "binary": c["binary"],
            "models": {
                k: v for k, v in c["models"].items() if k.startswith("32/") or k in c["origins"]
            },
            "cases": [
                case
                for case in read(root / "cases.json")
                if case["codec"] in (CODECS[0], "identity")
            ],
            "question": "P37 measured a phase-remix ablation on older P36 models. P86 localized a first-step power response before limiting. Does retaining magnitude crossover and using model phase on active frames materially change the actual ten-second original-reference spectral tradeoff for fixed P85 endpoints versus their parents? All 18 works on MP3 and clean stereo, all eight endpoints and both parents. Compare within graph and paired difference of endpoint-minus-parent effects by recording with seed71/2000. No selection, production intervention, or percentage attribution.",
        }
        registered(plan, out / "registration.json")
        receipt(
            [
                root / "registered.json",
                root / "pairs.json",
                out / "executed.py",
                out / "registration.json",
            ],
            out / "prepared.json",
        )
    else:
        checked_receipt(out / "prepared.json")
        plan = read(out / "registration.json")
        if plan["input"] != str(root) or sha256_file(Path(__file__)) != sha256_file(
            out / "executed.py"
        ):
            raise ValueError("registered input changed")
    try:
        if args.mode == "render":
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for caseid in pool.map(render, ((out, plan, case) for case in plan["cases"])):
                    print("scored", caseid, flush=True)
        else:
            assess(out, root, plan)
    except BaseException:
        registered({"traceback": traceback.format_exc()}, out / (args.mode + "-failure.json"))
        raise


if __name__ == "__main__":
    main()
