"""P116: bounded GRU context for the native envelope mode on long streams.

Diagnosis (`diagnose_stream_p116.py`, exposed panels only): the preserved P113
GRU was trained on 256-frame segments (32 warmup) but is deployed as one
unbounded stream. Its missing-band level drifts downward with stream position
(seed 2: window bias -4.9 dB in the first 8 s, -10.3 dB after 56 s), while
restarting it at the training length keeps the error flat. The 10-s panels of
P107-P113 therefore understate deployed error.

Change under test (no training): the same P113 weights with
`context_period_frames = 256`, i.e. two GRU instances restarted from a zero
state every 256 hops, staggered by 128, crossfaded in log10 so that only states
aged [32, 256) - the ages the training segments supervised - contribute. The
constants come from the P113 training recipe, not from any panel.

Evaluation is native (soundex-stream-eval, SmoothKnee, P111 gate [0, 6] dB) on a
newly reserved 24-work panel with 64-s scored excerpts. Final, frozen artifacts
only. SPDX-License-Identifier: Apache-2.0
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.audio_prep import (  # noqa: E402
    align_codec_pair,
    encode_decode_ffmpeg,
    estimate_delay_samples,
)
from data.protocol import load_recipe_from_profile  # noqa: E402
from data.source_quality import inspect_master  # noqa: E402
from evaluation import envelope_fill as ef  # noqa: E402
from evaluation import missing_band  # noqa: E402
from evaluation.restoration_evidence import strict_paired_recordings  # noqa: E402
from evaluation.rust_bridge import read_sxa, write_sxa  # noqa: E402
from export_envelope import write  # noqa: E402
from models.envelope_predictor import EnvelopePredictor  # noqa: E402
from scripts import run_envelope_fresh_p112 as p112  # noqa: E402
from scripts import run_envelope_gate_p111 as p111  # noqa: E402
from scripts import run_envelope_p108 as p108  # noqa: E402
from scripts.run_envelope_native_p110 import smooth_knee  # noqa: E402
from scripts.score_missing_band import check_lag  # noqa: E402

REPO = p108.REPO
PANEL = REPO / "data/runs/reserved-panel-p116-20261129"
P113_RUN = REPO / "data/runs/envelope-scale-p113-20261124"
PRESERVED = REPO / "data/preserved/p113-envelope-scale"
SEEDS = (1, 2)
BURN, HOP = p112.BURN, p112.HOP
CODECS = p112.CODECS
SECONDS = 64  # Scored excerpt; crop adds 2 s lead-in and 2 s tail.
PARTS = 4  # Reported 16-s parts of the scored excerpt.
CONTEXT = (256, 32)  # P113 segment_frames and warmup_frames.
GATE = tuple(p111.GATE_DB)
HEADLINE = (
    "missing_lsd_db",
    "missing_erb_rmse_db",
    "missing_erb_bias_db",
    "missing_temporal_corr",
    "preserved_lsd_db",
    "preserved_complex_rel",
    "clean_hf_error_dbfs",
)
RULES = (
    "Prospective; registered before the P116 panel audio is prepared or any P116 render "
    "exists. Paths: native soundex-stream-eval, SmoothKnee, gate [0, 6] dB, 64-s scored "
    "excerpts; 'stream' = preserved P113 artifacts (unbounded GRU state), 'bounded' = the "
    "same weights with context_period_frames 256 (two instances, stagger 128, warmup 32). "
    "(0) Precondition, exposed P113 panel: native bounded recording means within 0.1 dB "
    "of the bounded Python proxy through SmoothKnee (missing ERB RMS, clean preserved "
    "LSD), and the rebuilt binary reproduces the preserved P113 stream renders; otherwise "
    "attribute before reading quality. (1) Primary, state policy: in both seeds, bounded "
    "minus stream missing-region half-ERB RMS has a paired recording-bootstrap 95% "
    "interval below zero AND bounded minus stream clean preserved LSD is not an "
    "'increase' (interval not entirely above zero). (2) Candidate: in both seeds, bounded "
    "ERB RMS below the native P74 parent (interval below zero) AND clean preserved LSD "
    "versus P74 not an 'increase'. (3) Runtime: realtime_bench Envelope mode, 48 kHz "
    "stereo and 44.1 kHz stereo, SmoothKnee: bounded worker processing max below 2.0 ms "
    "per hop; stream compute and availability reported beside it; no retries to pass. "
    "(4) Reported: stream minus P74, untreated, missing LSD, bias, temporal correlation, "
    "paired preserved LSD, clean HF dBFS, per codec, per genre, per 16-s part. No "
    "threshold or constant changes after scoring; no promotion or listening claim."
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(seed):
    state = torch.load(
        PRESERVED / f"p113-deficit-id25-{seed}.pth", map_location="cpu", weights_only=False
    )
    model = EnvelopePredictor("band", state["config"]["hidden"], state["config"]["layers"])
    model.load_state_dict(state["model"])
    return model.eval()


def stream_artifact(seed):
    return PRESERVED / f"p113-deficit-id25-gate0-6-{seed}.sxenv"


def export(out):
    """Bounded artifacts: the preserved P113 weights with the context header."""
    (out / "artifacts").mkdir(exist_ok=False)
    arts = {}
    for seed in SEEDS:
        ckpt = PRESERVED / f"p113-deficit-id25-{seed}.pth"
        path = out / "artifacts" / f"p113-deficit-id25-gate0-6-bounded256-{seed}.sxenv"
        header = write(
            load_model(seed),
            "deficit",
            path,
            warmup_frames=CONTEXT[1],
            fill_gate_db=GATE,
            context_period_frames=CONTEXT[0],
            provenance={"checkpoint_sha256": sha(ckpt), "study": "P116", "weights": "P113"},
        )
        stream_header = _header(stream_artifact(seed))
        if header["payload_sha256"] != stream_header["payload_sha256"]:
            raise ValueError("bounded artifact must carry exactly the P113 weights")
        arts[str(seed)] = {
            "bounded": {"path": str(path), "sha256": sha(path)},
            "stream": {"path": str(stream_artifact(seed)), "sha256": sha(stream_artifact(seed))},
            "payload_sha256": header["payload_sha256"],
        }
    return arts


def _header(path):
    raw = Path(path).read_bytes()
    length = int.from_bytes(raw[8:12], "little")
    return json.loads(raw[12 : 12 + length])


def freeze_binary(out, binary):
    (out / "bin").mkdir(exist_ok=False)
    frozen = out / "bin" / "soundex-stream-eval"
    shutil.copy2(binary, frozen)
    return frozen


def register(out, binary, commit):
    if not (PANEL / "evaluation-catalog.jsonl").exists():
        raise ValueError("reserve the P116 panel before registering")
    out.mkdir(parents=True, exist_ok=False)
    arts = export(out)
    frozen = freeze_binary(out, binary)
    code = [
        Path(__file__).resolve(),
        ROOT / "scripts/diagnose_stream_p116.py",
        ROOT / "scripts/diagnose_window_bias_p116.py",
        ROOT / "evaluation/envelope_fill.py",
        ROOT / "evaluation/missing_band.py",
        ROOT / "export_envelope.py",
        REPO / "crates/soundex-core/src/envelope.rs",
        REPO / "crates/soundex-core/src/channel.rs",
    ]
    registration = {
        "study": "p116-bounded-context",
        "registered": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "commit": commit,
        "rules": RULES,
        "context": {
            "period_frames": CONTEXT[0],
            "warmup_frames": CONTEXT[1],
            "stagger": CONTEXT[0] // 2,
        },
        "gate_db": list(GATE),
        "seconds": SECONDS,
        "parts": PARTS,
        "codecs": list(CODECS),
        "artifacts": arts,
        "binary": {"path": str(frozen), "sha256": sha(frozen), "built_from": commit},
        "p74": {
            "graph": str(p112.P74_GRAPH),
            "graph_sha256": sha(p112.P74_GRAPH),
            "bridge": str(p112.P74_BRIDGE),
            "bridge_sha256": sha(p112.P74_BRIDGE),
        },
        "panel_catalog_sha256": sha(PANEL / "evaluation-catalog.jsonl"),
        "ffmpeg": p112.P88["ffmpeg"],
        "profile": p112.P88["profile"],
        "development_evidence": [
            "data/runs/window-bias-p116-20261129",
            "data/runs/stream-diagnosis-p116-20261129",
            "data/runs/bounded-dev-p116-20261129",
        ],
        # Committed blobs, not the working tree (which may hold unrelated edits).
        "code_sha256": {
            str(p.relative_to(REPO)): hashlib.sha256(
                subprocess.run(
                    ["git", "show", f"{commit}:{p.relative_to(REPO)}"],
                    cwd=REPO,
                    check=True,
                    capture_output=True,
                ).stdout
            ).hexdigest()
            for p in code
        },
    }
    (out / "registration.json").write_text(json.dumps(registration, indent=1))
    print(json.dumps({"artifacts": arts, "binary": registration["binary"]}, indent=1))


def frozen(out):
    reg = json.loads((out / "registration.json").read_text())
    for seed, art in reg["artifacts"].items():
        for kind in ("bounded", "stream"):
            if sha(art[kind]["path"]) != art[kind]["sha256"]:
                raise ValueError(f"artifact drift: seed {seed} {kind}")
    if sha(reg["binary"]["path"]) != reg["binary"]["sha256"]:
        raise ValueError("binary drift")
    return reg


def prepare(out):
    """P87/P88/P112 pair preparation with a 64-s scored excerpt."""
    reg = frozen(out)
    panel = out / "panel"
    panel.mkdir(exist_ok=False)
    os.environ["PATH"] = str(Path(reg["ffmpeg"]).parent) + os.pathsep + os.environ["PATH"]
    recipe = load_recipe_from_profile(Path(reg["profile"]))
    codecs = [next(k for k in recipe.codecs if k.id == name) for name in CODECS]
    crop = SECONDS + 4
    cases = []
    sources = p108.jsonl(PANEL / "evaluation-catalog.jsonl")
    for i, s in enumerate(sources):
        directory = panel / "inputs" / f"{i:02d}"
        directory.mkdir(parents=True)
        q = inspect_master(Path(s["path"]), s["audio_sha256"])
        if (
            q["review_flags"]
            or q["decoded_pcm_sha256"] != s["decoded_pcm_sha256"]
            or q["channels"] != 2
        ):
            raise ValueError("stereo source integrity changed")
        rate, sr = (44100, 48000)[i % 2], q["sample_rate"]
        start = int((q["duration_seconds"] - crop) * (0.25, 0.65)[i % 2] * sr)
        original, actual = sf.read(
            s["path"], start=start, frames=crop * sr, dtype="float32", always_2d=True
        )
        if actual != sr or original.shape != (crop * sr, 2):
            raise ValueError("incomplete simultaneous stereo source")
        g = math.gcd(sr, rate)
        clean = np.ascontiguousarray(
            resample_poly(original, rate // g, sr // g, axis=0), dtype=np.float32
        )
        origin = 2 * rate - (BURN - 1) * HOP
        frames = math.ceil((BURN * HOP + SECONDS * rate) / HOP) * HOP
        reference = clean[origin : origin + frames]
        write_sxa(directory / "reference.sxa", reference, rate)
        for codec in [*codecs, None]:
            label = codec.id if codec else "identity"
            if codec:
                pair = align_codec_pair(
                    clean, encode_decode_ffmpeg(clean, rate, codec), rate, recipe
                )
                lo = origin - max(0, -pair.offset_samples)
                matched, wave = pair.clean[lo : lo + frames], pair.degraded[lo : lo + frames]
            else:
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
            write_sxa(directory / f"{label}.sxa", wave, rate)
            cases.append(
                {
                    "id": f"{i:02d}-{label}",
                    "index": i,
                    "source": s["audio_sha256"],
                    "genre": s["genre"],
                    "author": s["author"],
                    "role": "paired" if codec else "identity",
                    "codec": label,
                    "rate": rate,
                    "input": str(directory / f"{label}.sxa"),
                    "ref": str(directory / "reference.sxa"),
                    "residual": list(map(int, residual)),
                }
            )
    (panel / "cases.json").write_text(json.dumps(cases, indent=1))
    print(json.dumps({"cases": len(cases), "works": len(sources)}))


def _stream_eval(binary, artifact, source, work):
    work.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        SOUNDEX_EVAL_ENHANCEMENT_MODE="envelope",
        SOUNDEX_EVAL_LIMITER_MODE="smooth-knee",
    )
    subprocess.run(
        [
            str(binary),
            str(artifact),
            str(source),
            str(work / "output.sxa"),
            str(work / "report.json"),
            "offline",
        ],
        env=env,
        check=True,
        capture_output=True,
    )
    wave, _ = read_sxa(work / "output.sxa")
    return wave


def _scores(wave, ref, dry, rate, role):
    s = missing_band.score(wave, ref, dry, rate)
    s["clean_hf_error_dbfs"] = p111.hf_error_dbfs(wave, dry, rate) if role == "identity" else None
    return s


def _correspond_case(task):
    out, case, reg = task
    torch.set_num_threads(1)
    dry, rate = read_sxa(REPO / case["input"])
    ref, _ = read_sxa(REPO / case["ref"])
    begin, n = BURN * HOP - HOP, rate * 10
    rows = []
    for seed in SEEDS:
        art = reg["artifacts"][str(seed)]
        work = out / "correspondence" / case["id"]
        native = _stream_eval(
            reg["binary"]["path"],
            art["bounded"]["path"],
            REPO / case["input"],
            work / f"bounded_{seed}",
        )
        check_lag(native, dry, rate, 0)
        proxy, _ = ef.render(
            dry, rate, "band_deficit", model=load_model(seed), gate_db=GATE, context=CONTEXT
        )
        proxy = smooth_knee(proxy)
        stream = _stream_eval(
            reg["binary"]["path"],
            art["stream"]["path"],
            REPO / case["input"],
            work / f"stream_{seed}",
        )
        preserved, _ = read_sxa(
            P113_RUN / "renders" / "p113" / case["id"] / f"p113_{seed}" / "output.sxa"
        )
        sl = slice(begin, begin + n)
        err = native[sl] - proxy[sl]
        rows.append(
            {
                "case": case["id"],
                "role": case["role"],
                "source": case["source"],
                "seed": seed,
                "native": _scores(native[sl], ref[sl], dry[sl], rate, case["role"]),
                "proxy": _scores(proxy[sl], ref[sl], dry[sl], rate, case["role"]),
                "error_to_signal_db": float(
                    10 * np.log10((np.sum(err**2) + 1e-30) / (np.sum(native[sl] ** 2) + 1e-30))
                ),
                "stream_max_abs_vs_preserved_p113": float(np.max(np.abs(stream - preserved))),
            }
        )
    return rows


def correspond(out, workers):
    reg = frozen(out)
    cases = json.loads((P113_RUN / "panel" / "cases.json").read_text())
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(_correspond_case, [(out, c, reg) for c in cases]):
            rows.extend(r)
    with (out / "correspondence-records.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {}
    for seed in SEEDS:
        for role, key in (("paired", "missing_erb_rmse_db"), ("identity", "preserved_lsd_db")):
            g = defaultdict(list)
            for r in rows:
                if r["seed"] == seed and r["role"] == role and r["native"][key] is not None:
                    g[r["source"]].append((r["native"][key], r["proxy"][key]))
            m = np.mean([np.mean(v, 0) for v in g.values()], 0)
            summary[f"seed{seed}/{role}/{key}"] = {
                "native": float(m[0]),
                "proxy": float(m[1]),
                "delta": float(m[0] - m[1]),
                "within_0_1_db": bool(abs(m[0] - m[1]) <= 0.1),
            }
        sel = [r for r in rows if r["seed"] == seed]
        summary[f"seed{seed}/error_to_signal_db"] = {
            "median": float(np.median([r["error_to_signal_db"] for r in sel])),
            "worst": float(np.max([r["error_to_signal_db"] for r in sel])),
        }
        summary[f"seed{seed}/stream_max_abs_vs_preserved_p113"] = float(
            np.max([r["stream_max_abs_vs_preserved_p113"] for r in sel])
        )
    (out / "correspondence.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _evaluate_case(task):
    out, case, reg = task
    dry, rate = read_sxa(case["input"])
    ref, _ = read_sxa(case["ref"])
    begin, n = BURN * HOP - HOP, rate * SECONDS
    target, mask_dry = ref[begin : begin + n], dry[begin : begin + n]
    work = out / "renders" / case["id"]
    waves = {"untreated": mask_dry}
    p74_dir = work / "p74"
    p74_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(p112.P74_BRIDGE),
            str(p112.P74_GRAPH),
            case["input"],
            str(p74_dir / "output.sxa"),
            str(p74_dir / "runtime.json"),
            "1",
        ],
        env=p112.environment(),
        check=True,
        capture_output=True,
    )
    p74, _ = read_sxa(p74_dir / "output.sxa")
    check_lag(p74, dry, rate, HOP)
    waves["p74_parent"] = p74[begin + HOP : begin + HOP + n]
    for seed in SEEDS:
        art = reg["artifacts"][str(seed)]
        for kind in ("stream", "bounded"):
            wave = _stream_eval(
                reg["binary"]["path"], art[kind]["path"], case["input"], work / f"{kind}_{seed}"
            )
            check_lag(wave, dry, rate, 0)
            waves[f"{kind}_seed{seed}"] = wave[begin : begin + n]
    rows = []
    part = n // PARTS
    for label, wave in waves.items():
        if not np.isfinite(wave).all():
            raise ValueError(f"nonfinite {label} {case['id']}")
        scores = _scores(wave, target, mask_dry, rate, case["role"])
        scores["peak_abs"] = float(np.abs(wave).max())
        parts = []
        for k in range(PARTS):
            sl = slice(k * part, (k + 1) * part)
            s = missing_band.score(wave[sl], target[sl], mask_dry[sl], rate)
            parts.append({m: s[m] for m in HEADLINE if m in s})
        rows.append(
            {
                "case": case["id"],
                "codec": case["codec"],
                "role": case["role"],
                "source": case["source"],
                "genre": case["genre"],
                "path": label,
                "scores": scores,
                "parts": parts,
            }
        )
    return rows


def evaluate(out, workers):
    reg = frozen(out)
    cases = json.loads((out / "panel" / "cases.json").read_text())
    (out / "evaluation-frozen.json").write_text(
        json.dumps(
            {
                "artifacts": reg["artifacts"],
                "binary_sha256": reg["binary"]["sha256"],
                "frozen": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
            indent=1,
        )
    )
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(_evaluate_case, [(out, c, reg) for c in cases]):
            rows.extend(r)
    with (out / "records.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summarize(out, rows)


def _means(rows, path, metric, *, codec="all", genre="all", part=None):
    g = defaultdict(list)
    for r in rows:
        if (
            r["path"] != path
            or codec not in ("all", r["codec"])
            or genre not in ("all", r["genre"])
        ):
            continue
        v = r["scores"].get(metric) if part is None else r["parts"][part].get(metric)
        if v is not None:
            g[r["source"]].append(v)
    return float(np.mean([np.mean(v) for v in g.values()])) if g else None


def summarize(out, rows):
    paths = sorted({r["path"] for r in rows})
    summary, contrasts = {}, {}
    for role in ("paired", "identity"):
        sel = [r for r in rows if r["role"] == role]
        groups = [("all", "all")]
        groups += (
            [(c, "all") for c in sorted({r["codec"] for r in sel})] if role == "paired" else []
        )
        groups += [("all", g) for g in sorted({r["genre"] for r in sel})]
        for codec, genre in groups:
            summary[f"{role}/codec={codec}/genre={genre}"] = {
                p: {m: _means(sel, p, m, codec=codec, genre=genre) for m in HEADLINE} for p in paths
            }
        for k in range(PARTS):
            summary[f"{role}/part{k}"] = {
                p: {m: _means(sel, p, m, part=k) for m in HEADLINE[:5]} for p in paths
            }
        use = HEADLINE if role == "identity" else HEADLINE[:-1]
        trimmed = [{**r, "scores": {k: r["scores"][k] for k in use}} for r in sel]
        for seed in SEEDS:
            for a, b in (
                (f"bounded_seed{seed}", f"stream_seed{seed}"),
                (f"bounded_seed{seed}", "p74_parent"),
                (f"stream_seed{seed}", "p74_parent"),
                (f"bounded_seed{seed}", "untreated"),
            ):
                c = strict_paired_recordings(trimmed, a, b)
                contrasts[f"{role}: {a} - {b}"] = {
                    k: {
                        "mean_delta": c[k].get("mean_delta"),
                        "ci95": c[k].get("paired_source_bootstrap_95"),
                        "sources": c[k].get("sources"),
                        "undefined": [u[:12] for u in c[k].get("undefined_sources", [])],
                        "adverse": len(c[k].get("adverse_sources", [])),
                    }
                    for k in use
                }
            if role == "paired":
                for k in range(PARTS):
                    part_rows = [
                        {
                            **r,
                            "scores": {
                                "missing_erb_rmse_db": r["parts"][k].get("missing_erb_rmse_db")
                            },
                        }
                        for r in sel
                    ]
                    c = strict_paired_recordings(
                        part_rows, f"bounded_seed{seed}", f"stream_seed{seed}"
                    )
                    m = c["missing_erb_rmse_db"]
                    contrasts[f"paired part{k}: bounded_seed{seed} - stream_seed{seed}"] = {
                        "mean_delta": m.get("mean_delta"),
                        "ci95": m.get("paired_source_bootstrap_95"),
                        "sources": m.get("sources"),
                    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "contrasts.json").write_text(json.dumps(contrasts, indent=1))
    print(json.dumps({"rows": len(rows)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=("register", "correspond", "prepare", "evaluate", "summarize")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--commit")
    parser.add_argument("--workers", type=int, default=12)
    a = parser.parse_args()
    if a.stage == "register":
        if a.binary is None or a.commit is None:
            raise SystemExit("register requires --binary and --commit")
        register(a.out, a.binary, a.commit)
    elif a.stage == "correspond":
        correspond(a.out, a.workers)
    elif a.stage == "prepare":
        prepare(a.out)
    elif a.stage == "evaluate":
        evaluate(a.out, a.workers)
    else:
        summarize(a.out, p108.jsonl(a.out / "records.jsonl"))


if __name__ == "__main__":
    main()
