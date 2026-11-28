"""Joint native long-excerpt evaluation of P115 and P117 on the fresh P115 and P114 panels.

Both studies registered their rules before training (P115 amended after P116,
before registration). This script freezes every endpoint, artifact and the
renderer, declares the excerpt policy and sensitivity subsets, and only then
prepares and scores the panels:

* native soundex-stream-eval (the frozen P116 binary), SmoothKnee, gate [0, 6] dB;
* 64-s scored excerpts (shorter works: duration - 4 s, declared at registration);
* every model path rendered streaming and with bounded context 256/32;
* comparators: untreated, the native P74 parent and preserved P113 (P116 artifacts).

Declared before scoring: rights-screen flags per work (P115's primary subset)
and the P114 works whose authors also contribute accepted expansion training
works (source-disjoint, not artist-disjoint; reported as a sensitivity subset).
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import json
import math
import os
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
from data.rights_screen import POLICY_VERSION, screen  # noqa: E402
from data.source_quality import inspect_master  # noqa: E402
from evaluation import missing_band  # noqa: E402
from evaluation.restoration_evidence import strict_paired_recordings  # noqa: E402
from evaluation.rust_bridge import read_sxa, write_sxa  # noqa: E402
from export_envelope import write  # noqa: E402
from models.envelope_predictor import EnvelopePredictor  # noqa: E402
from scripts import run_bounded_context_p116 as p116  # noqa: E402
from scripts import run_envelope_carried_p117 as p117  # noqa: E402
from scripts import run_envelope_diverse_p115 as p115  # noqa: E402
from scripts import run_envelope_fresh_p112 as p112  # noqa: E402
from scripts import run_envelope_p108 as p108  # noqa: E402
from scripts.score_missing_band import check_lag  # noqa: E402

REPO = p108.REPO
PANELS = {
    "p115": REPO / "data/runs/reserved-panel-p115-20261125/evaluation-catalog.jsonl",
    "p114": REPO / "data/runs/reserved-panel-p114-20261124/evaluation-catalog.jsonl",
}
P115_RUN = p117.P115_RUN
P117_RUN = REPO / "data/runs/envelope-carried-p117-20261129"
P116_RUN = REPO / "data/runs/bounded-context-p116-20261129"
ACCEPTANCE = REPO / "data/catalogs/expansion-review-acceptance.jsonl"
SECONDS, PARTS = 64, 4
SEEDS = (1, 2)
CONTEXT = (256, 32)
GATE = tuple(p115.CONFIG["gate_db"])
HEADLINE = p116.HEADLINE


def sha(path):
    return p108.sha(path)


def _model_paths():
    """label -> (kind, run, arm, seed) for every trained model path."""
    paths = {}
    for seed in SEEDS:
        paths[f"p113_s{seed}"] = ("p113", None, None, seed)
        for arm in ("A", "B"):
            paths[f"p115{arm}_s{seed}"] = ("p115", P115_RUN, arm, seed)
        for arm in ("carried", "restart"):
            paths[f"p117{arm}_s{seed}"] = ("p117", P117_RUN, arm, seed)
    return paths


def _export_p115(out):
    arts = {}
    for seed in SEEDS:
        for arm in ("A", "B"):
            d = P115_RUN / "training" / f"{arm}-{seed}"
            receipt = json.loads((d / "complete.json").read_text())
            if sha(d / "endpoint.pth") != receipt["endpoint_sha256"]:
                raise ValueError(f"P115 endpoint drift {arm}-{seed}")
            state = torch.load(d / "endpoint.pth", map_location="cpu", weights_only=False)
            model = EnvelopePredictor("band", state["hidden"], p115.CONFIG["layers"])
            model.load_state_dict(state["model"])
            for kind, period in (("stream", None), ("bounded", CONTEXT[0])):
                path = out / "artifacts" / f"p115-{arm}-{seed}-{kind}.sxenv"
                write(
                    model.eval(),
                    "deficit",
                    path,
                    warmup_frames=p115.CONFIG["warmup_frames"],
                    fill_gate_db=GATE,
                    context_period_frames=period,
                    provenance={"checkpoint_sha256": receipt["endpoint_sha256"], "study": "P115"},
                )
                arts[f"p115{arm}_s{seed}/{kind}"] = {"path": str(path), "sha256": sha(path)}
    return arts


def register(out, commit):
    out.mkdir(parents=True, exist_ok=False)
    (out / "artifacts").mkdir()
    arts = _export_p115(out)
    frozen117 = json.loads((P117_RUN / "evaluation-frozen.json").read_text())["artifacts"]
    for arm in ("carried", "restart"):
        for seed in SEEDS:
            for kind in ("stream", "bounded"):
                a = frozen117[f"{arm}-{seed}-{kind}"]
                if sha(a["path"]) != a["sha256"]:
                    raise ValueError("P117 artifact drift")
                arts[f"p117{arm}_s{seed}/{kind}"] = a
    reg116 = json.loads((P116_RUN / "registration.json").read_text())
    for seed in SEEDS:
        for kind in ("stream", "bounded"):
            a = reg116["artifacts"][str(seed)][kind]
            if sha(a["path"]) != a["sha256"]:
                raise ValueError("P113 artifact drift")
            arts[f"p113_s{seed}/{kind}"] = a
    if sha(reg116["binary"]["path"]) != reg116["binary"]["sha256"]:
        raise ValueError("binary drift")
    accepted_authors = sorted(
        {r["author"] for r in p108.jsonl(ACCEPTANCE) if r["status"] == "accepted"}
    )
    works = {}
    for panel, catalog in PANELS.items():
        for r in p108.jsonl(catalog):
            meta = json.loads(Path(r["source_metadata_path"]).read_text())
            duration = r["source_quality"]["duration_seconds"]
            works[r["audio_sha256"]] = {
                "panel": panel,
                "genre": r["genre"],
                "author": r["author"],
                "screen_pass": not screen(r, meta),
                "accepted_author": r["author"] in accepted_authors,
                "seconds": int(min(SECONDS, math.floor(duration) - 4)),
            }
    registration = {
        "study": "p115-p117-long-evaluation",
        "registered": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "commit": commit,
        "p115_rules": json.loads((P115_RUN / "registration.json").read_text())["rules"],
        "p117_rules": json.loads((P117_RUN / "registration.json").read_text())["rules"],
        "excerpt_policy": f"{SECONDS} s scored, or duration - 4 s when shorter; {PARTS} equal parts",
        "sensitivity": [
            "P115 primary subset: rights-screen-passing works; all works also reported",
            "P117 primary set: all works",
            "Both: excluding P114 works by authors of accepted expansion training works",
        ],
        "rights_screen": POLICY_VERSION,
        "accepted_authors": accepted_authors,
        "works": works,
        "artifacts": arts,
        "binary": reg116["binary"],
        "p74": reg116["p74"],
        "panel_catalog_sha256": {k: sha(v) for k, v in PANELS.items()},
        "ffmpeg": p112.P88["ffmpeg"],
        "profile": p112.P88["profile"],
    }
    (out / "registration.json").write_text(json.dumps(registration, indent=1))
    print(
        json.dumps(
            {
                "artifacts": len(arts),
                "works": len(works),
                "screen_pass": sum(w["screen_pass"] for w in works.values()),
                "accepted_author_works": sum(w["accepted_author"] for w in works.values()),
                "short": {k[:12]: w["seconds"] for k, w in works.items() if w["seconds"] < SECONDS},
            }
        )
    )


def _frozen(out):
    reg = json.loads((out / "registration.json").read_text())
    for label, a in reg["artifacts"].items():
        if sha(a["path"]) != a["sha256"]:
            raise ValueError(f"artifact drift {label}")
    if sha(reg["binary"]["path"]) != reg["binary"]["sha256"]:
        raise ValueError("binary drift")
    return reg


def prepare(out):
    """P87/P88/P112/P116 pair preparation with the registered excerpt length per work."""
    reg = _frozen(out)
    os.environ["PATH"] = str(Path(reg["ffmpeg"]).parent) + os.pathsep + os.environ["PATH"]
    recipe = load_recipe_from_profile(Path(reg["profile"]))
    codecs = [next(k for k in recipe.codecs if k.id == name) for name in p116.CODECS]
    burn, hop = p116.BURN, p116.HOP
    cases = []
    for panel, catalog in PANELS.items():
        for i, s in enumerate(p108.jsonl(catalog)):
            seconds = reg["works"][s["audio_sha256"]]["seconds"]
            crop = seconds + 4
            directory = out / "panel" / panel / f"{i:02d}"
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
                resample_poly(original, rate // g, sr // g, axis=0), np.float32
            )
            origin = 2 * rate - (burn - 1) * hop
            frames = math.ceil((burn * hop + seconds * rate) / hop) * hop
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
                        "id": f"{panel}-{i:02d}-{label}",
                        "panel": panel,
                        "source": s["audio_sha256"],
                        "role": "paired" if codec else "identity",
                        "codec": label,
                        "rate": rate,
                        "seconds": seconds,
                        "input": str(directory / f"{label}.sxa"),
                        "ref": str(directory / "reference.sxa"),
                        "residual": list(map(int, residual)),
                    }
                )
    (out / "cases.json").write_text(json.dumps(cases, indent=1))
    print(json.dumps({"cases": len(cases)}))


def _evaluate_case(task):
    out, case, reg = task
    dry, rate = read_sxa(case["input"])
    ref, _ = read_sxa(case["ref"])
    begin, n = p116.BURN * p116.HOP - p116.HOP, rate * case["seconds"]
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
    check_lag(p74, dry, rate, p116.HOP)
    waves["p74_parent"] = p74[begin + p116.HOP : begin + p116.HOP + n]
    for label in _model_paths():
        for kind in ("stream", "bounded"):
            art = reg["artifacts"][f"{label}/{kind}"]["path"]
            wave = p116._stream_eval(
                reg["binary"]["path"], art, case["input"], work / f"{label}_{kind}"
            )
            check_lag(wave, dry, rate, 0)
            waves[f"{label}_{kind}"] = wave[begin : begin + n]
    rows, part = [], n // PARTS
    for label, wave in waves.items():
        if not np.isfinite(wave).all():
            raise ValueError(f"nonfinite {label} {case['id']}")
        scores = p116._scores(wave, target, mask_dry, rate, case["role"])
        scores["peak_abs"] = float(np.abs(wave).max())
        parts = []
        for k in range(PARTS):
            sl = slice(k * part, (k + 1) * part)
            s = missing_band.score(wave[sl], target[sl], mask_dry[sl], rate)
            parts.append({m: s[m] for m in HEADLINE if m in s})
        rows.append(
            {
                "case": case["id"],
                "panel": case["panel"],
                "codec": case["codec"],
                "role": case["role"],
                "source": case["source"],
                "path": label,
                "scores": scores,
                "parts": parts,
            }
        )
    return rows


def evaluate(out, workers):
    reg = _frozen(out)
    cases = json.loads((out / "cases.json").read_text())
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(_evaluate_case, [(out, c, reg) for c in cases]):
            rows.extend(r)
    with (out / "records.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summarize(out, rows)


def _contrast(rows, a, b, metrics):
    use = [
        {**r, "scores": {m: r["scores"].get(m) for m in metrics}}
        for r in rows
        if r["path"] in (a, b)
    ]
    c = strict_paired_recordings(use, a, b)
    return {
        m: {
            "mean_delta": c[m].get("mean_delta"),
            "ci95": c[m].get("paired_source_bootstrap_95"),
            "sources": c[m].get("sources"),
            "undefined": len(c[m].get("undefined_sources", [])),
            "positive_sources": len(c[m].get("adverse_sources", [])),
        }
        for m in metrics
    }


def _parts(rows, path, first, last, metric="missing_erb_rmse_db"):
    """Pseudo-rows comparing the last and first part of one path (same cases)."""
    out = []
    for r in rows:
        if r["path"] == path:
            for label, k in (("last", last), ("first", first)):
                out.append({**r, "path": label, "scores": {metric: r["parts"][k].get(metric)}})
    return out


def summarize(out, rows):
    reg = json.loads((out / "registration.json").read_text())
    works = reg["works"]
    paired_m = [m for m in HEADLINE if m != "clean_hf_error_dbfs"]
    clean_m = ["preserved_lsd_db", "clean_hf_error_dbfs"]
    subsets = {
        "all": lambda r: True,
        "screen_pass": lambda r: works[r["source"]]["screen_pass"],
        "no_accepted_author": lambda r: not works[r["source"]]["accepted_author"],
    }
    scopes = {"pooled": None, "p115": "p115", "p114": "p114"}
    contrasts, summary = {}, {}
    for sub_name, keep in subsets.items():
        for scope, panel in scopes.items():
            sel = [r for r in rows if keep(r) and (panel is None or r["panel"] == panel)]
            paired = [r for r in sel if r["role"] == "paired"]
            clean = [r for r in sel if r["role"] == "identity"]
            key = f"{sub_name}/{scope}"
            summary[key] = {}
            for p in sorted({r["path"] for r in sel}):
                summary[key][p] = {}
                for role, group, ms in (("paired", paired, paired_m), ("identity", clean, clean_m)):
                    for m in ms:
                        g = defaultdict(list)
                        for r in group:
                            if r["path"] == p and r["scores"].get(m) is not None:
                                g[r["source"]].append(r["scores"][m])
                        summary[key][p][f"{role}/{m}"] = (
                            float(np.mean([np.mean(v) for v in g.values()])) if g else None
                        )
            for s in SEEDS:
                pairs = [
                    # P115 rules 1-3 (bounded deployment), streaming reported.
                    (f"p115A_s{s}_bounded", f"p113_s{s}_bounded"),
                    (f"p115B_s{s}_bounded", f"p115A_s{s}_bounded"),
                    (f"p115A_s{s}_bounded", "p74_parent"),
                    (f"p115B_s{s}_bounded", "p74_parent"),
                    (f"p115A_s{s}_stream", f"p113_s{s}_stream"),
                    # P117 rules 2 and 4, reported contrasts.
                    (f"p117carried_s{s}_stream", f"p117restart_s{s}_bounded"),
                    (f"p117carried_s{s}_stream", "p74_parent"),
                    (f"p117carried_s{s}_stream", f"p117carried_s{s}_bounded"),
                    (f"p117restart_s{s}_stream", f"p117restart_s{s}_bounded"),
                    (f"p117carried_s{s}_stream", f"p115A_s{s}_bounded"),
                    (f"p117carried_s{s}_stream", f"p113_s{s}_bounded"),
                    (f"p117restart_s{s}_bounded", f"p115A_s{s}_bounded"),
                ]
                for a, b in pairs:
                    contrasts[f"{key}/paired: {a} - {b}"] = _contrast(paired, a, b, paired_m)
                    contrasts[f"{key}/identity: {a} - {b}"] = _contrast(clean, a, b, clean_m)
                # P117 rule 3: last minus first 16-s part, carried streaming; restart streaming control.
                for path in (
                    f"p117carried_s{s}_stream",
                    f"p117restart_s{s}_stream",
                    f"p113_s{s}_stream",
                ):
                    c = _contrast(
                        _parts(paired, path, 0, PARTS - 1), "last", "first", ["missing_erb_rmse_db"]
                    )
                    contrasts[f"{key}/paired parts: {path} last - first"] = c
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "contrasts.json").write_text(json.dumps(contrasts, indent=1))
    print(json.dumps({"rows": len(rows), "contrasts": len(contrasts)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("register", "prepare", "evaluate", "summarize"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--commit")
    parser.add_argument("--workers", type=int, default=12)
    a = parser.parse_args()
    if a.stage == "register":
        if a.commit is None:
            raise SystemExit("register requires --commit")
        register(a.out, a.commit)
    elif a.stage == "prepare":
        prepare(a.out)
    elif a.stage == "evaluate":
        evaluate(a.out, a.workers)
    else:
        summarize(a.out, p108.jsonl(a.out / "records.jsonl"))


if __name__ == "__main__":
    main()
