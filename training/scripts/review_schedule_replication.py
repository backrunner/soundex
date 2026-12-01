"""Score frozen P85 endpoints on reserved stereo masters and the P84 recheck."""

import argparse
import fcntl
import itertools
import subprocess
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from data.broad_coverage import BoundedEnvelopeClips
from data.causal_study import load_sources
from evaluation.adapter_runtime import environment
from evaluation.longform_review import aligned_output, score_audio
from evaluation.realized_relation_updates import scores_v2
from evaluation.reporting import write_json_report
from evaluation.restoration_evidence import extended_panel, strict_paired_recordings
from evaluation.rust_bridge import read_sxa
from models.fused_spectrum import BURN
from scripts.audit_phase_routing import native
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_continuation_factorial import batch_pool
from scripts.run_longform_review import CODECS, checked_receipt, receipt, render
from scripts.run_schedule_replication import check_reservations


def score(wave, reference, rate, historical=None):
    original = score_audio(wave, reference, rate) if historical is None else historical
    measured = extended_panel(wave, reference, rate)
    # Historical and P81 band envelope rulers use different support and scaling.
    combined = {
        ("historical_" + k if k in measured["metrics"] else k): v for k, v in original.items()
    }
    return {**combined, **measured["metrics"]}, measured["resolutions"]


def select_cases(cases, sources):
    panel = [c for c in cases if c["excerpt"] == c["source_index"] % 2]
    expected = {(r["audio_sha256"], codec) for r in sources for codec in (*CODECS, "identity")}
    if len(panel) != len(expected) or {(c["source"], c["codec"]) for c in panel} != expected:
        raise ValueError("incomplete prospective source/codec coverage")
    return panel


def render_case(task):
    root, config, case = task
    torch.set_num_threads(1)
    report = root / "long" / case["id"]
    done = report / "complete.json"
    if done.exists():
        checked_receipt(done)
        return read(report / "records.json")
    target, rate = read_sxa(Path(case["reference"]))
    dry, dry_rate = read_sxa(Path(case["input"]))
    start, count = case["score_start"], case["score_length"]
    ref = target[start : start + count]
    if dry.shape != target.shape or dry_rate != rate or rate != case["rate"] or count != rate * 10:
        raise ValueError("unmatched input or reference geometry")
    rows = []

    def add(label, kind, wave, old=None):
        metrics, res = score(wave, ref, rate, old)
        rows.append(
            {
                "source": case["source"],
                "case": case["id"],
                "codec": case["codec"],
                "role": case["role"],
                "path": kind + "/" + label,
                "scores": metrics,
                "resolutions": res,
            }
        )

    add("untreated", "native", dry[start : start + count])
    if case["codec"] == CODECS[0]:
        rows.append({**rows[0], "path": "raw/untreated"})
    files = []
    for label, graph in config["models"].items():
        directory = root / "renders" / label / case["id"]
        if case["codec"] == CODECS[0]:
            legacy = render(config, case, label, root)
            for kind, old in zip(("native", "raw"), legacy, strict=True):
                if old["path"] != kind + "/" + label:
                    raise ValueError("trace stage changed")
                buf, actual_rate = read_sxa(directory / (kind + ".sxa"))
                if actual_rate != rate:
                    raise ValueError("trace rate differs")
                add(label, kind, aligned_output(buf, start, count), old["scores"])
            files.append(directory / "complete.json")
        else:
            directory.mkdir(parents=True, exist_ok=True)
            cell = directory / "complete.json"
            if not cell.exists():
                if any(directory.iterdir()):
                    raise ValueError(f"incomplete render retained in {directory}")
                completed = subprocess.run(
                    [
                        config["binary"],
                        graph,
                        case["input"],
                        str(directory / "native.sxa"),
                        str(directory / "runtime.json"),
                        "1",
                    ],
                    env=environment(),
                    capture_output=True,
                    text=True,
                )
                (directory / "stderr.txt").write_text(completed.stderr)
                completed.check_returncode()
                receipt(list(directory.iterdir()), cell)
            checked_receipt(cell)
            runtime = read(directory / "runtime.json")
            buf, actual_rate = read_sxa(directory / "native.sxa")
            if (
                not runtime["finite"]
                or runtime["dsp_delay_samples"] != 128
                or actual_rate != rate
                or buf.shape != target.shape
            ):
                raise ValueError("native render failed geometry, delay or finite check")
            add(label, "native", aligned_output(buf, start, count))
            files.append(cell)
    registered(rows, report / "records.json")
    receipt([report / "records.json", *files], done)
    print("scored", case["id"], flush=True)
    return rows


def short_panel(root, c, graphs):
    rows, _ = load_sources(list(map(Path, c["manifests"])))
    draws = c["short"]
    used = {s["row_id"] for group in draws.values() for s in group}
    clips = BoundedEnvelopeClips(
        {k: rows[k] for k in used}, Path(c["detector"]), root / "short-cache", capacity=40
    )
    items = dict(zip(draws, batch_pool(draws.values(), clips), strict=True))
    p84 = read(Path(c["p84"]) / "records.json")
    result = []
    for draw, (obj, _) in items.items():
        batch = obj.batch
        region = slice(BURN * 128, batch["pcm"].shape[-1] - 128)
        for label, graph in graphs.items():
            if label in ("legacy", "identity_dsp", *c["origins"]):
                continue
            directory = root / "short" / label / draw
            if not (directory / "complete.json").is_file():
                wave, check = native(
                    Path(c["binary"]), Path(graph), batch, directory, True, trace_roles=(0, 4, 5, 9)
                )
                registered(check, directory / "check.json")
                if not check["passed"]:
                    raise ValueError("short diagnostic trace mismatch")
                values = scores_v2(wave[:, region], batch["clean_wave"][:, region], batch["rate"])
                registered(values, directory / "scores.json")
                receipt(
                    [p for p in directory.rglob("*") if p.is_file()], directory / "complete.json"
                )
            checked_receipt(directory / "complete.json")
            for i, metrics in enumerate(read(directory / "scores.json")):
                row = rows[draws[draw][i % 5]["row_id"]]
                result.append(
                    {
                        "source": row["source_checksum"],
                        "case": f"{draw}/{i}",
                        "role": "paired" if i < 5 else "identity",
                        "corpus": row["corpus"],
                        "path": label,
                        "scores": metrics,
                    }
                )
    labels = {
        **{"native/" + k + "/parent": k for k in c["origins"]},
        "native/identity_dsp": "identity_dsp",
        "untreated": "untreated",
    }
    for r in p84:
        if r["population"] == "transfer" and r["path"] in labels:
            i = int(r["case"].split("/")[1]) % 5
            if draws[str(r["draw"])][i] != r["sample"]["spec"]:
                raise ValueError("historical comparison crop changed")
            result.append(
                {
                    **{k: r[k] for k in ("source", "case", "role", "corpus", "scores")},
                    "path": labels[r["path"]],
                }
            )
    registered(result, root / "short-records.json")
    return result


def compare(rows, c, kind, controls):
    result = {}
    prefix = kind + "/" if kind else ""
    for seed, origin in itertools.product(c["schedules"], c["origins"]):
        arms = [seed + "/" + a + "/" + origin for a in ("fresh", "repeat")]
        pairs = [tuple(arms), *itertools.product(arms, [origin, *controls])]
        for a, b in pairs:
            result[a + "-vs-" + b] = strict_paired_recordings(rows, prefix + a, prefix + b)
    return result


def run(root, workers):
    checked_receipt(root / "prepare-complete.json")
    checked_receipt(root / "freeze-complete.json")
    checked_receipt(root / "prepared.json")
    c = read(root / "registration.json")
    check_reservations(c)
    verify(c["hashes"])
    frozen = read(root / "frozen.json")
    verify(frozen["hashes"])
    tasks = [
        (root, {"binary": c["binary"], "models": frozen["models"]}, case)
        for case in select_cases(read(root / "cases.json"), c["sources"])
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        long = [r for group in pool.map(render_case, tasks) for r in group]
    short = short_panel(root, c, frozen["models"])
    for role in ("paired", "identity"):
        selection = [r for r in long if r["role"] == role]
        for codec in ("all", *CODECS) if role == "paired" else ("identity",):
            subset = [r for r in selection if codec == "all" or r["codec"] == codec]
            results = compare(subset, c, "native", ["untreated", "legacy", "identity_dsp"])
            registered(results, root / "assessment" / "long" / role / (codec + ".json"))
            if codec == CODECS[0]:
                registered(
                    compare(subset, c, "raw", ["legacy", "identity_dsp", "untreated"]),
                    root / "assessment" / "raw-mp3.json",
                )
        for corpus in ("music_library", "speech_library"):
            subset = [r for r in short if r["role"] == role and r["corpus"] == corpus]
            registered(
                compare(subset, c, "", ["untreated", "identity_dsp"]),
                root / "assessment" / "short" / role / (corpus + ".json"),
            )
    check_reservations(c)
    verify(frozen["hashes"])
    files = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.suffix not in {".lock", ".log"}
        and not (p.parent == root and p.name == "complete.json")
    ]
    receipt(files, root / "complete.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = args.output.resolve()
    torch.set_num_threads(1)
    with (root / "review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "complete.json").exists():
            checked_receipt(root / "complete.json")
        else:
            try:
                run(root, args.workers)
            except BaseException:
                path = root / "review-failure.json"
                if not path.exists():
                    write_json_report({"traceback": traceback.format_exc()}, path)
                raise
