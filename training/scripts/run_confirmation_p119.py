"""P119: confirmatory native test of the frozen bounded envelope candidate.

Candidate: P115 arm A (seeds 1 and 2), the preferred qualifying arm under P115's
registered rules, deployed with bounded context 256/32. Artifacts, the renderer
and the P74 parent come frozen from `long-evaluation-p117-20261129` and are
re-verified by hash. The 32-work panel is newly reserved and has never been
scored or trained on. Rules are registered before any panel audio exists, and
nothing about the candidate, deployment or rules changes after scoring.
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.rights_screen import POLICY_VERSION, screen  # noqa: E402
from evaluation import missing_band  # noqa: E402
from evaluation.rust_bridge import read_sxa  # noqa: E402
from scripts import run_bounded_context_p116 as p116  # noqa: E402
from scripts import run_envelope_fresh_p112 as p112  # noqa: E402
from scripts import run_envelope_p108 as p108  # noqa: E402
from scripts import run_long_evaluation_p117 as lev  # noqa: E402
from scripts.score_missing_band import check_lag  # noqa: E402

REPO = p108.REPO
PANEL = REPO / "data/runs/reserved-panel-p119-20261129/evaluation-catalog.jsonl"
FROZEN = lev.REPO / "data/runs/long-evaluation-p117-20261129/registration.json"
PATHS = {  # label -> artifact key in the frozen long evaluation
    "candidate_s1": "p115A_s1/bounded",
    "candidate_s2": "p115A_s2/bounded",
    "p113_s1_bounded": "p113_s1/bounded",
    "p113_s2_bounded": "p113_s2/bounded",
}
TAIL_AUTHORS = ("Gamardah Fungus", "jlowery", "Daniel Birch & Ben Pegley")
RULES = (
    "Confirmatory; registered before any P119 panel audio. Frozen candidate: P115 arm A, seeds "
    "1 and 2, bounded context 256/32 (artifact hashes re-verified), frozen P116 renderer, "
    "SmoothKnee, gate [0, 6] dB, 64-s native excerpts (duration - 4 s when shorter) of a newly "
    "reserved 32-work panel. (1) Restoration: in both seeds, missing-region half-ERB RMS below "
    "the native P74 parent, paired recording-bootstrap 95% interval below zero. (2) Clean input: "
    "in both seeds, clean preserved LSD versus P74 not an 'increase' (interval not entirely above "
    "zero). (3) Retained band: paired preserved LSD versus P74 reported with its interval; a "
    "resolved increase is recorded as a tradeoff (exposed P115/P114 panels: +0.27/+0.28 dB), not "
    "a pass criterion. (4) Reported: P113 bounded, untreated, missing LSD, bias, temporal "
    "correlation, clean HF dBFS, per codec/genre/16-s part, and recording-level absolute "
    "missing-band dBFS of reference and render. Declared: authors of P118-diagnosed tail "
    "recordings also appear here (new works); no design used them. No change to candidate, "
    "deployment or rules after scoring; listening and real-device checks remain required "
    "before any promotion."
)


def register(out, commit):
    frozen = json.loads(FROZEN.read_text())
    out.mkdir(parents=True, exist_ok=False)
    arts = {}
    for label, key in PATHS.items():
        a = frozen["artifacts"][key]
        if p108.sha(a["path"]) != a["sha256"]:
            raise ValueError(f"artifact drift {key}")
        arts[label] = a
    if p108.sha(frozen["binary"]["path"]) != frozen["binary"]["sha256"]:
        raise ValueError("binary drift")
    works = {}
    for r in p108.jsonl(PANEL):
        meta = json.loads(Path(r["source_metadata_path"]).read_text())
        works[r["audio_sha256"]] = {
            "panel": "p119",
            "genre": r["genre"],
            "author": r["author"],
            "screen_pass": not screen(r, meta),
            "accepted_author": False,
            "tail_author": r["author"] in TAIL_AUTHORS,
            "seconds": int(min(lev.SECONDS, int(r["source_quality"]["duration_seconds"]) - 4)),
        }
    registration = {
        "study": "p119-confirmation",
        "registered": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "commit": commit,
        "rules": RULES,
        "candidate": "P115 arm A, bounded context 256/32",
        "rights_screen": POLICY_VERSION,
        "works": works,
        "artifacts": arts,
        "binary": frozen["binary"],
        "p74": frozen["p74"],
        "frozen_from": str(FROZEN),
        "frozen_from_sha256": p108.sha(FROZEN),
        "panel_catalog_sha256": p108.sha(PANEL),
        "ffmpeg": frozen["ffmpeg"],
        "profile": frozen["profile"],
    }
    (out / "registration.json").write_text(json.dumps(registration, indent=1))
    print(
        json.dumps(
            {
                "works": len(works),
                "tail_author_works": sum(w["tail_author"] for w in works.values()),
            }
        )
    )


def prepare(out):
    reg = json.loads((out / "registration.json").read_text())
    for label, a in reg["artifacts"].items():
        if p108.sha(a["path"]) != a["sha256"]:
            raise ValueError(f"artifact drift {label}")
    lev.PANELS = {"p119": PANEL}  # Reuse the frozen long-excerpt preparation for this panel.
    lev._frozen = lambda _out: reg
    lev.prepare(out)


def _case(task):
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
    for label, art in reg["artifacts"].items():
        wave = p116._stream_eval(reg["binary"]["path"], art["path"], case["input"], work / label)
        check_lag(wave, dry, rate, 0)
        waves[label] = wave[begin : begin + n]
    rows, part = [], n // lev.PARTS
    xd, hz = missing_band.calibrated_stft(mask_dry, rate)
    xr, _ = missing_band.calibrated_stft(target, rate)
    mask = missing_band.missing_mask(np.square(np.abs(xd)), np.square(np.abs(xr)), hz)
    pr = np.square(np.abs(xr))
    for label, wave in waves.items():
        if not np.isfinite(wave).all():
            raise ValueError(f"nonfinite {label} {case['id']}")
        scores = p116._scores(wave, target, mask_dry, rate, case["role"])
        parts = []
        for k in range(lev.PARTS):
            sl = slice(k * part, (k + 1) * part)
            s = missing_band.score(wave[sl], target[sl], mask_dry[sl], rate)
            parts.append({m: s[m] for m in lev.HEADLINE if m in s})
        absolute = None
        if case["role"] == "paired" and mask.any():
            pw = np.square(np.abs(missing_band.calibrated_stft(wave, rate)[0]))
            levels = []
            for ch in range(len(mask)):
                er = pr[ch][:, mask[ch]].sum(-1)
                on = er > missing_band.ACTIVE_FRAME_MS
                if mask[ch].any() and on.any():
                    levels.append(
                        [
                            10 * np.log10(er[on].mean()),
                            10 * np.log10(pw[ch][:, mask[ch]].sum(-1)[on].mean() + 1e-30),
                        ]
                    )
            absolute = np.mean(levels, 0).tolist() if levels else None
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
                "missing_dbfs_ref_render": absolute,
            }
        )
    return rows


def evaluate(out, workers):
    reg = json.loads((out / "registration.json").read_text())
    for label, a in reg["artifacts"].items():
        if p108.sha(a["path"]) != a["sha256"]:
            raise ValueError(f"artifact drift {label}")
    cases = json.loads((out / "cases.json").read_text())
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(_case, [(out, c, reg) for c in cases]):
            rows.extend(r)
    with (out / "records.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summarize(out, rows)


def summarize(out, rows):
    works = json.loads((out / "registration.json").read_text())["works"]
    paired_m = [m for m in lev.HEADLINE if m != "clean_hf_error_dbfs"]
    clean_m = ["preserved_lsd_db", "clean_hf_error_dbfs"]
    paired = [r for r in rows if r["role"] == "paired"]
    clean = [r for r in rows if r["role"] == "identity"]
    contrasts, summary = {}, {}
    for a, b in (
        ("candidate_s1", "p74_parent"),
        ("candidate_s2", "p74_parent"),
        ("candidate_s1", "p113_s1_bounded"),
        ("candidate_s2", "p113_s2_bounded"),
        ("candidate_s1", "untreated"),
        ("candidate_s2", "untreated"),
    ):
        contrasts[f"paired: {a} - {b}"] = lev._contrast(paired, a, b, paired_m)
        contrasts[f"identity: {a} - {b}"] = lev._contrast(clean, a, b, clean_m)
    for s in (1, 2):
        c = lev._contrast(
            lev._parts(paired, f"candidate_s{s}", 0, lev.PARTS - 1),
            "last",
            "first",
            ["missing_erb_rmse_db"],
        )
        contrasts[f"paired parts: candidate_s{s} last - first"] = c
    groups = [("all", None, None)]
    groups += [(f"genre={g}", "genre", g) for g in sorted({w["genre"] for w in works.values()})]
    groups += [(f"codec={c}", "codec", c) for c in sorted({r["codec"] for r in paired})]

    def keep(r, kind, value):
        if kind == "genre":
            return works[r["source"]]["genre"] == value
        return kind is None or r["codec"] == value

    for name, kind, value in groups:
        summary[name] = {}
        for p in sorted({r["path"] for r in rows}):
            summary[name][p] = {}
            for role, group, ms in (("paired", paired, paired_m), ("identity", clean, clean_m)):
                for m in ms:
                    g = defaultdict(list)
                    for r in group:
                        if (
                            r["path"] == p
                            and keep(r, kind, value)
                            and r["scores"].get(m) is not None
                        ):
                            g[r["source"]].append(r["scores"][m])
                    summary[name][p][f"{role}/{m}"] = (
                        float(np.mean([np.mean(v) for v in g.values()])) if g else None
                    )
    worst = defaultdict(list)
    for r in paired:
        if (
            r["path"] == "candidate_s1"
            and r["missing_dbfs_ref_render"]
            and r["scores"]["missing_erb_rmse_db"] is not None
        ):
            worst[r["source"]].append(
                [r["scores"]["missing_erb_rmse_db"], *r["missing_dbfs_ref_render"]]
            )
    summary["candidate_s1_recordings"] = sorted(
        (
            {
                "source": k[:12],
                "genre": works[k]["genre"],
                "author": works[k]["author"],
                "erb_rmse": float(np.mean(v, 0)[0]),
                "ref_dbfs": float(np.mean(v, 0)[1]),
                "render_dbfs": float(np.mean(v, 0)[2]),
            }
            for k, v in worst.items()
        ),
        key=lambda t: -t["erb_rmse"],
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "contrasts.json").write_text(json.dumps(contrasts, indent=1))
    print(json.dumps({"rows": len(rows), "contrasts": len(contrasts)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("register", "prepare", "evaluate", "summarize"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--commit")
    parser.add_argument("--workers", type=int, default=14)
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
