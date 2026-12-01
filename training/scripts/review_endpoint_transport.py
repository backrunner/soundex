"""P87 matched stereo wave, frame and interference assessment."""

import csv
import itertools
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from evaluation.adapter_runtime import environment
from evaluation.adjacent_overlap import HOP, frame_scores, reference_frames, trace_spectra
from evaluation.fidelity_calibration import assess_wave
from evaluation.realized_complex import realized_hf_terms
from evaluation.restoration_evidence import extended_panel, strict_paired_recordings
from evaluation.rust_bridge import read_sxa
from models.fused_spectrum import BURN
from scripts.audit_phase_transport import STAGES
from scripts.run_consistency_followup import read, registered
from scripts.run_continuation_factorial import effects
from scripts.run_longform_review import CODECS, checked_receipt, receipt


def positive_flux(wave, rate):
    size = 1024
    w = np.hanning(size + 1)[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(wave.T, size, axis=-1)[:, :: size // 4]
    z = np.fft.rfft(frames * w)
    sides = np.full(size // 2 + 1, 2.0)
    sides[[0, -1]] = 1.0
    high = np.fft.rfftfreq(size, 1 / rate) >= 8000
    mag = np.abs(z[..., high]) * np.sqrt(sides[high] / (size * (w @ w)))
    return np.maximum(np.diff(mag, axis=1), 0)


@torch.no_grad()
def wave_metrics(wave, reference, rate):
    if wave.shape != reference.shape or wave.ndim != 2 or wave.shape[1] != 2:
        raise ValueError("matched simultaneous stereo required")
    a, b = [torch.from_numpy(np.ascontiguousarray(x.T)).double() for x in (wave, reference)]
    rates = torch.full((2, 1), rate)
    metrics = {k: float(np.mean(v)) for k, v in assess_wave(a, b, rates).items()}
    hf = realized_hf_terms(a, b, rates)
    metrics["realized_complex"] = float(hf["complex"].mean())
    for name in (
        "prediction_power",
        "reference_power",
        "magnitude_error_power",
        "phase_interaction_power",
    ):
        metrics["hf_" + name] = float(sum(row[name] for row in hf["bands"]).mean() / 3)
    metrics["hf_signed_power_error"] = (
        metrics["hf_prediction_power"] - metrics["hf_reference_power"]
    )
    metrics["hf_absolute_power_error"] = abs(metrics["hf_signed_power_error"])
    v2 = extended_panel(wave, reference, rate)
    metrics.update(v2["metrics"])
    fa, fb = (positive_flux(x, rate) for x in (wave, reference))
    err = float(np.mean(((fa - fb) ** 2).sum(-1)) ** 0.5)
    scale = float(np.mean((fb**2).sum(-1)) ** 0.5)
    metrics.update(
        hf_attack_error_rms=err,
        hf_attack_reference_rms=scale,
        hf_attack_relative=err / scale if scale > 1e-12 else None,
    )
    return metrics, v2["resolutions"]


def native(binary, graph, source, directory, mode):
    directory.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            binary,
            graph,
            str(source),
            str(directory / "output.sxa"),
            str(directory / "runtime.json"),
            "1",
            *([mode] if mode else []),
        ],
        env=environment(),
        capture_output=True,
        text=True,
    )
    (directory / "stderr.txt").write_text(result.stderr)
    result.check_returncode()
    wave, rate = read_sxa(directory / "output.sxa")
    report = read(directory / "runtime.json")
    if (
        not report["finite"]
        or report["channels"] != 2
        or report["dsp_delay_samples"] != HOP
        or report["sample_rate"] != rate
    ):
        raise ValueError("native output contract mismatch")
    return wave, report


def render_case(task):
    root, c, case = task
    torch.set_num_threads(1)
    directory = root / "renders" / case["id"]
    if (directory / "complete.json").exists():
        checked_receipt(directory / "complete.json")
        return case["id"]
    dry, rate = read_sxa(Path(case["input"]))
    ref, sr = read_sxa(Path(case["ref"]))
    if not (rate == sr == case["rate"]) or dry.shape != ref.shape:
        raise ValueError("case alignment drift")
    scored = BURN * HOP
    begin = scored - HOP
    n = rate * 10
    m = (512 - BURN - 1) * HOP
    if len(ref) < scored + n:
        raise ValueError("short final score support")
    records = []

    def add(label, stage, metrics):
        records.append(
            {
                "path": label,
                "stage": stage,
                "role": case["role"],
                "codec": case["codec"],
                "source": case["source"],
                "case": case["id"],
                "scores": metrics,
            }
        )

    for stage, length in (("long", n), ("short/native", m)):
        if stage == "long" or case["short_input"]:
            values, _ = wave_metrics(dry[begin : begin + length], ref[begin : begin + length], rate)
            add("untreated", stage, values)
    for label, graph in c["models"].items():
        cell = directory / label
        if (cell / "complete.json").exists():
            checked_receipt(cell / "complete.json")
            records.extend(read(cell / "records.json"))
            continue
        before = len(records)
        final, _ = native(c["binary"], graph, case["input"], cell, None)
        if final.shape != ref.shape:
            raise ValueError("final native timeline mismatch")
        vals, res = wave_metrics(final[scored : scored + n], ref[begin : begin + n], rate)
        add(label, "long", vals)
        resolutions = {"long": res}
        if case["short_input"]:
            short_clean = ref[: 512 * HOP]
            target = short_clean[begin : begin + m]
            clean_frames = reference_frames(short_clean)
            with tempfile.TemporaryDirectory(dir=cell) as temp:
                short, report = native(
                    c["binary"], graph, case["short_input"], Path(temp), "stages"
                )
                if not np.array_equal(short, final[: len(short)]) or len(short) != 512 * HOP:
                    raise ValueError("traced short stereo PCM differs from long native prefix")
                hops = report["traces"]
                spectra = trace_spectra(hops, 2)
                waves = {
                    k: np.asarray([[ch[k] for ch in h["dsp"]] for h in hops], dtype=np.float32)
                    .transpose(0, 2, 1)
                    .reshape(-1, 2)
                    for k in STAGES[:-1]
                }
                waves["native"] = short
                checks = {}
                for stage in STAGES:
                    wave = waves[stage][scored : scored + m]
                    vals, res = wave_metrics(wave, target, rate)
                    add(label, "short/" + stage, vals)
                    resolutions["short/" + stage] = res
                    if stage in spectra:
                        vals, checks[stage] = frame_scores(spectra[stage], clean_frames, rate, wave)
                        add(label, "frame/" + stage, vals)
                # Persist all observed stage samples and the exact FP32 dB/phase fields
                # used for reconstruction; context and timings are not quality measures.
                arrays = {
                    k: np.asarray([h[k] for h in hops], dtype=np.float32)
                    for k in ("features", "prediction")
                }
                for k in (
                    "active",
                    "fused_db",
                    "fused_phase",
                    "magnitude_weights",
                    "phase_weights",
                ):
                    arrays[k] = np.asarray(
                        [[ch[k] for ch in h["dsp"]] for h in hops], dtype=np.float32
                    )
                np.savez_compressed(cell / "stages.npz", **waves, **arrays)
                registered(checks, cell / "parity.json")
        registered(resolutions, cell / "resolutions.json")
        registered(records[before:], cell / "records.json")
        receipt(list(cell.iterdir()), cell / "complete.json")
    registered(records, directory / "records.json")
    receipt(
        [
            directory / "records.json",
            *[directory / label / "complete.json" for label in c["models"]],
        ],
        directory / "complete.json",
    )
    return case["id"]


def contrasts(c, stage):
    for seed, arm, origin in itertools.product(("851", "852"), ("fresh", "repeat"), c["origins"]):
        cell = f"{seed}/{arm}/{origin}"
        for step in ("1", "32"):
            label = step + "/" + cell
            yield label, origin
            if arm == "fresh":
                yield label, f"{step}/{seed}/repeat/{origin}"
        yield "32/" + cell, "1/" + cell
        if stage in ("long", "short/native"):
            for name in ("untreated", "legacy", "identity_dsp"):
                yield "32/" + cell, name


def assess(root, c, cases):
    records = []
    for case in cases:
        directory = root / "renders" / case["id"]
        checked_receipt(directory / "complete.json")
        for label in c["models"]:
            checked_receipt(directory / label / "complete.json")
        records.extend(read(directory / "records.json"))
    stages = sorted({r["stage"] for r in records})
    destination = root / "assessment"
    destination.mkdir(exist_ok=True)
    with (destination / "comparisons.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "stage",
                "stratum",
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
            ]
        )
        for stage in stages:
            for stratum in (
                ("all-paired", *CODECS, "identity") if stage == "long" else (CODECS[0], "identity")
            ):
                rows = [
                    r
                    for r in records
                    if r["stage"] == stage
                    and (
                        r["codec"] == stratum or (stratum == "all-paired" and r["role"] == "paired")
                    )
                ]
                pairs = {}
                for a, b in contrasts(c, stage):
                    result = strict_paired_recordings(rows, a, b)
                    pairs[a + "-vs-" + b] = result
                    for k, v in result.items():
                        writer.writerow(
                            [
                                stage,
                                stratum,
                                a,
                                b,
                                k,
                                v["sources"],
                                len(v["undefined_sources"]),
                                v.get("candidate_mean"),
                                v.get("control_mean"),
                                v.get("mean_delta"),
                                *v.get("paired_source_bootstrap_95", (None, None)),
                            ]
                        )
                registered(pairs, destination / stage / (stratum + ".json"))
    # Test the change of the optimizer response across two matched stages on each
    # recording. Comparing two marginal intervals is not an interval for this change.
    for codec in (CODECS[0], "identity"):
        changes = {}
        for a, b in contrasts(c, "short/magnitude_ola"):
            diffs = []
            for stage in ("magnitude_ola", "phase_ola"):
                rows = [
                    r for r in records if r["codec"] == codec and r["stage"] == "short/" + stage
                ]
                diffs += effects(rows, a, b, stage)
            changes[a + "-vs-" + b] = strict_paired_recordings(diffs, "phase_ola", "magnitude_ola")
        registered(changes, destination / "phase-minus-magnitude" / (codec + ".json"))
    receipt(
        [
            root / "registered.json",
            root / "pairs.json",
            root / "renders.json",
            *(p for p in destination.rglob("*") if p.is_file()),
        ],
        root / "complete.json",
    )
