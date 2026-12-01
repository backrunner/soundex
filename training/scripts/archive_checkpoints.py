#!/usr/bin/env python3
"""Archive milestone SoundEx checkpoints into `data/preserved/` and maintain SHA-256 ledgers.

Non-destructively organizes milestone `.pth`, `.onnx`, and `.sxenv` checkpoints into structured
vault directories under `data/preserved/`, exports missing P122/P123 seed-2 `.sxenv` artifacts,
updates complete `PRESERVED.json` receipts, and generates a global SHA-256 inventory across
`data/preserved/`, `data/runs/`, and `data/archive/`.

Usage:
  training/.venv/bin/python training/scripts/archive_checkpoints.py --execute
  training/.venv/bin/python training/scripts/archive_checkpoints.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TRAINING_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_ROOT.parent
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

CHECKPOINT_EXTS = {".pth", ".pt", ".onnx", ".sxenv", ".safetensors", ".ckpt"}


@dataclass(frozen=True)
class CopyRule:
    src_rel: str
    dest_name: str


@dataclass(frozen=True)
class VaultSpec:
    vault_id: str
    name: str
    status: str
    report: str
    runtime: str
    copies: tuple[CopyRule, ...] = ()
    preserve_existing_receipt_fields: bool = True


VAULT_SPECS: tuple[VaultSpec, ...] = (
    VaultSpec(
        vault_id="p074-phase-temporal-parents",
        name="P74 phase-temporal training parents (seeds 20261012/20261013 x magnitude/phase)",
        status=(
            "experimental; frozen P74 parent checkpoints and ONNX exports referenced across "
            "P75-P119 comparisons; NOT released or default weights"
        ),
        report="docs/studies/phase-temporal-p74.md",
        runtime="EnhancementMode::Neural (diagnostic four-input graph; native context-replay)",
        copies=(
            CopyRule(
                "data/runs/phase-temporal-training-p74-20261110/training/20261012-magnitude/endpoint.pth",
                "20261012-magnitude-endpoint.pth",
            ),
            CopyRule(
                "data/runs/phase-temporal-training-p74-20261110/exports/20261012-magnitude/diagnostic.onnx",
                "20261012-magnitude-diagnostic.onnx",
            ),
            CopyRule(
                "data/runs/phase-temporal-training-p74-20261110/training/20261012-phase/endpoint.pth",
                "20261012-phase-endpoint.pth",
            ),
            CopyRule(
                "data/runs/phase-temporal-training-p74-20261110/exports/20261012-phase/diagnostic.onnx",
                "20261012-phase-diagnostic.onnx",
            ),
            CopyRule(
                "data/runs/phase-temporal-training-p74-20261110/training/20261013-magnitude/endpoint.pth",
                "20261013-magnitude-endpoint.pth",
            ),
            CopyRule(
                "data/runs/phase-temporal-training-p74-20261110/exports/20261013-magnitude/diagnostic.onnx",
                "20261013-magnitude-diagnostic.onnx",
            ),
            CopyRule(
                "data/runs/phase-temporal-training-p74-20261110/training/20261013-phase/endpoint.pth",
                "20261013-phase-endpoint.pth",
            ),
            CopyRule(
                "data/runs/phase-temporal-training-p74-20261110/exports/20261013-phase/diagnostic.onnx",
                "20261013-phase-diagnostic.onnx",
            ),
        ),
    ),
    VaultSpec(
        vault_id="p107-best-p74-20261013-magnitude",
        name="p74-20261013-magnitude",
        status=(
            "experimental; best frozen trained model on P107 missing-band rulers; "
            "NOT promoted, NOT a released or default weight"
        ),
        report="docs/studies/missing-band-baseline-p107.md",
        runtime="Four-input experimental graph; runs through soundex-context-replay",
    ),
    VaultSpec(
        vault_id="p108-envelope-predictor",
        name="P108 half-ERB band envelope vs per-bin predictor (seeds 1 and 2)",
        status="experimental; baseline study checkpoints comparing half-ERB band vs bin parameterization",
        report="docs/studies/envelope-predictor-p108.md",
        runtime="PyTorch EnvelopePredictor (FFT 256 / hop 128); Python evaluation proxy",
        copies=(
            CopyRule(
                "data/runs/envelope-predictor-p108-20261122/training/band-1/endpoint.pth",
                "band-1.pth",
            ),
            CopyRule(
                "data/runs/envelope-predictor-p108-20261122/training/band-2/endpoint.pth",
                "band-2.pth",
            ),
            CopyRule(
                "data/runs/envelope-predictor-p108-20261122/training/bin-1/endpoint.pth",
                "bin-1.pth",
            ),
            CopyRule(
                "data/runs/envelope-predictor-p108-20261122/training/bin-2/endpoint.pth",
                "bin-2.pth",
            ),
        ),
    ),
    VaultSpec(
        vault_id="p109-envelope-deficit-id25",
        name="p109 deficit target, 25% identity share (both registered seeds, .pth and .sxenv)",
        status="experimental; registered P109 primary candidate and P110/P111 native `.sxenv` exports",
        report="docs/studies/envelope-clean-preservation-p109.md",
        runtime="EnhancementMode::Envelope (gate [0, 6] dB)",
    ),
    VaultSpec(
        vault_id="p113-envelope-scale",
        name="P113 scaled multi-genre envelope predictor (seeds 1 and 2, .pth and .sxenv)",
        status="experimental; met P113 primary rule on 24-work multi-genre panel; NOT promoted",
        report="docs/studies/envelope-scale-p113.md",
        runtime="EnhancementMode::Envelope with SmoothKnee limiter",
    ),
    VaultSpec(
        vault_id="p116-bounded-context",
        name="P116 bounded-context P113 staggered `.sxenv` exports (`context_period_frames = 256`)",
        status="experimental; fixed unbounded-stream drift with staggered 256/32 context restarts",
        report="docs/studies/bounded-context-p116.md",
        runtime="EnhancementMode::Envelope (bounded context_period_frames = 256, warmup = 32)",
        copies=(
            CopyRule(
                "data/runs/bounded-context-p116-20261129/artifacts/p113-deficit-id25-gate0-6-bounded256-1.sxenv",
                "p113-deficit-id25-gate0-6-bounded256-1.sxenv",
            ),
            CopyRule(
                "data/runs/bounded-context-p116-20261129/artifacts/p113-deficit-id25-gate0-6-bounded256-2.sxenv",
                "p113-deficit-id25-gate0-6-bounded256-2.sxenv",
            ),
        ),
    ),
    VaultSpec(
        vault_id="p115-p119-confirmed-envelope",
        name="P115 expansion arms (A:128, B:192) & P119 confirmed bounded-context `.sxenv` suite",
        status=(
            "experimental; P115-A bounded candidate confirmed on 32 never-scored P119 works "
            "(-2.38 / -2.21 dB ERB RMS vs P74); NOT promoted or released"
        ),
        report="docs/studies/confirmation-p119.md",
        runtime="EnhancementMode::Envelope (bounded 256/32 and stream controls), SmoothKnee limiter",
        copies=(
            CopyRule(
                "data/runs/envelope-diverse-p115-20261129/training/A-1/endpoint.pth", "p115-A-1.pth"
            ),
            CopyRule(
                "data/runs/envelope-diverse-p115-20261129/training/A-2/endpoint.pth", "p115-A-2.pth"
            ),
            CopyRule(
                "data/runs/envelope-diverse-p115-20261129/training/B-1/endpoint.pth", "p115-B-1.pth"
            ),
            CopyRule(
                "data/runs/envelope-diverse-p115-20261129/training/B-2/endpoint.pth", "p115-B-2.pth"
            ),
            CopyRule(
                "data/runs/long-evaluation-p117-20261129/artifacts/p115-A-1-bounded.sxenv",
                "p115-A-1-bounded.sxenv",
            ),
            CopyRule(
                "data/runs/long-evaluation-p117-20261129/artifacts/p115-A-1-stream.sxenv",
                "p115-A-1-stream.sxenv",
            ),
            CopyRule(
                "data/runs/long-evaluation-p117-20261129/artifacts/p115-A-2-bounded.sxenv",
                "p115-A-2-bounded.sxenv",
            ),
            CopyRule(
                "data/runs/long-evaluation-p117-20261129/artifacts/p115-A-2-stream.sxenv",
                "p115-A-2-stream.sxenv",
            ),
            CopyRule(
                "data/runs/long-evaluation-p117-20261129/artifacts/p115-B-1-bounded.sxenv",
                "p115-B-1-bounded.sxenv",
            ),
            CopyRule(
                "data/runs/long-evaluation-p117-20261129/artifacts/p115-B-1-stream.sxenv",
                "p115-B-1-stream.sxenv",
            ),
            CopyRule(
                "data/runs/long-evaluation-p117-20261129/artifacts/p115-B-2-bounded.sxenv",
                "p115-B-2-bounded.sxenv",
            ),
            CopyRule(
                "data/runs/long-evaluation-p117-20261129/artifacts/p115-B-2-stream.sxenv",
                "p115-B-2-stream.sxenv",
            ),
        ),
    ),
    VaultSpec(
        vault_id="p117-carried-vs-restart",
        name="P117 carried-state envelope vs matched restart control (seeds 1 and 2)",
        status="failed/archived control comparison; carried state hurt fresh sources (+2.16 / +1.65 dB ERB RMS)",
        report="docs/studies/envelope-carried-p117.md",
        runtime="EnhancementMode::Envelope (carried vs restart comparative `.sxenv` exports)",
        copies=(
            CopyRule(
                "data/runs/envelope-carried-p117-20261129/training/carried-1/endpoint.pth",
                "p117-carried-1.pth",
            ),
            CopyRule(
                "data/runs/envelope-carried-p117-20261129/training/carried-2/endpoint.pth",
                "p117-carried-2.pth",
            ),
            CopyRule(
                "data/runs/envelope-carried-p117-20261129/training/restart-1/endpoint.pth",
                "p117-restart-1.pth",
            ),
            CopyRule(
                "data/runs/envelope-carried-p117-20261129/training/restart-2/endpoint.pth",
                "p117-restart-2.pth",
            ),
            CopyRule(
                "data/runs/envelope-carried-p117-20261129/artifacts/p117-carried-1-bounded.sxenv",
                "p117-carried-1-bounded.sxenv",
            ),
            CopyRule(
                "data/runs/envelope-carried-p117-20261129/artifacts/p117-carried-1-stream.sxenv",
                "p117-carried-1-stream.sxenv",
            ),
            CopyRule(
                "data/runs/envelope-carried-p117-20261129/artifacts/p117-carried-2-bounded.sxenv",
                "p117-carried-2-bounded.sxenv",
            ),
            CopyRule(
                "data/runs/envelope-carried-p117-20261129/artifacts/p117-carried-2-stream.sxenv",
                "p117-carried-2-stream.sxenv",
            ),
            CopyRule(
                "data/runs/envelope-carried-p117-20261129/artifacts/p117-restart-1-bounded.sxenv",
                "p117-restart-1-bounded.sxenv",
            ),
            CopyRule(
                "data/runs/envelope-carried-p117-20261129/artifacts/p117-restart-1-stream.sxenv",
                "p117-restart-1-stream.sxenv",
            ),
            CopyRule(
                "data/runs/envelope-carried-p117-20261129/artifacts/p117-restart-2-bounded.sxenv",
                "p117-restart-2-bounded.sxenv",
            ),
            CopyRule(
                "data/runs/envelope-carried-p117-20261129/artifacts/p117-restart-2-stream.sxenv",
                "p117-restart-2-stream.sxenv",
            ),
        ),
    ),
    VaultSpec(
        vault_id="p121-stereo-ms-predictor",
        name="P121 causal mid/side treble width predictor (seeds 1 and 2)",
        status="experimental; met P121 learning rule on exposed panels; ported to native `.sxenv` `stereo_fill`",
        report="docs/studies/stereo-holes-p120-p122.md",
        runtime="StereoPredictor (hidden=128, layers=2, 235,809 parameters) -> 9-hop delayed-mid decorrelator",
        copies=(
            CopyRule(
                "data/runs/stereo-ms-p121-20261201/training/stereo-1/endpoint.pth",
                "p121-stereo-1.pth",
            ),
            CopyRule(
                "data/runs/stereo-ms-p121-20261201/training/stereo-2/endpoint.pth",
                "p121-stereo-2.pth",
            ),
        ),
    ),
    VaultSpec(
        vault_id="p123-envelope-holes-stereo",
        name="P123 full native chain (P115-A s1/s2 bounded envelope + P122 holes + P121 learned stereo s1/s2)",
        status=(
            "experimental; native Rust port of P122/P123 chains (both seeds); NOT promoted or released; "
            "pending P123 ABX listener evidence and fresh-panel confirmation"
        ),
        report="docs/studies/stereo-holes-p120-p122.md",
        runtime="EnhancementMode::Envelope with LimiterMode::SmoothKnee (stereo stage active on 2ch streams)",
        copies=(
            CopyRule(
                "data/runs/long-evaluation-p117-20261129/artifacts/p115-A-2-bounded.sxenv",
                "p115-A-2-bounded.sxenv",
            ),
        ),
    ),
)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file using streaming OS file digest."""
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def ensure_seed2_sxenv_exports(repo_root: Path, vault_dir: Path) -> None:
    """Export P122/P123 seed-2 native `.sxenv` binaries into `vault_dir` if absent and checkpoints exist."""
    env_ckpt = repo_root / "data/runs/envelope-diverse-p115-20261129/training/A-2/endpoint.pth"
    stereo_ckpt = repo_root / "data/runs/stereo-ms-p121-20261201/training/stereo-2/endpoint.pth"
    p122_out = vault_dir / "p122-bounded-holes-s2.sxenv"
    p123_out = vault_dir / "p123-full-chain-s2.sxenv"

    if (p122_out.is_file() and p123_out.is_file()) or not env_ckpt.is_file():
        return

    import torch

    import export_envelope
    from models.envelope_predictor import EnvelopePredictor
    from models.stereo_predictor import StereoPredictor

    env_state = torch.load(env_ckpt, map_location="cpu", weights_only=False)
    ecfg = env_state.get("config", {})
    e_hidden = int(env_state.get("hidden", ecfg.get("hidden", 128)))
    e_layers = int(ecfg.get("layers", 2))
    e_warmup = int(ecfg.get("warmup_frames", 32))
    gate_db = list(ecfg.get("gate_db", [0.0, 6.0]))

    env_model = EnvelopePredictor("band", e_hidden, e_layers)
    env_model.load_state_dict(env_state["model"])
    env_model.eval()
    env_sha = sha256_file(env_ckpt)

    if not p122_out.is_file():
        export_envelope.write(
            env_model,
            "deficit",
            p122_out,
            warmup_frames=e_warmup,
            fill_gate_db=gate_db,
            context_period_frames=256,
            hole_fill={"gate_db": gate_db, "hole_db": 10.0, "seed": 122},
            provenance={
                "envelope_checkpoint": str(env_ckpt.relative_to(repo_root)).replace("\\", "/"),
                "envelope_checkpoint_sha256": env_sha,
                "study": "P122/P115-A",
            },
        )

    if not p123_out.is_file() and stereo_ckpt.is_file():
        stereo_state = torch.load(stereo_ckpt, map_location="cpu", weights_only=False)
        scfg = stereo_state.get("config", {})
        s_hidden = int(scfg.get("hidden", 128))
        s_layers = int(scfg.get("layers", 2))
        s_warmup = int(scfg.get("warmup_frames", 32))
        stereo_model = StereoPredictor(s_hidden, s_layers)
        stereo_model.load_state_dict(stereo_state["model"])
        stereo_model.eval()
        stereo_sha = sha256_file(stereo_ckpt)
        export_envelope.write(
            env_model,
            "deficit",
            p123_out,
            warmup_frames=e_warmup,
            fill_gate_db=gate_db,
            context_period_frames=256,
            hole_fill={"gate_db": gate_db, "hole_db": 10.0, "seed": 122},
            stereo_model=stereo_model,
            stereo_fill={
                "warmup_frames": s_warmup,
                "context_period_frames": 256,
                "gate_db": gate_db,
            },
            provenance={
                "envelope_checkpoint": str(env_ckpt.relative_to(repo_root)).replace("\\", "/"),
                "envelope_checkpoint_sha256": env_sha,
                "stereo_checkpoint": str(stereo_ckpt.relative_to(repo_root)).replace("\\", "/"),
                "stereo_checkpoint_sha256": stereo_sha,
                "study": "P123/P122/P121/P115-A",
            },
        )


def sync_vaults(repo_root: Path) -> list[dict[str, Any]]:
    """Populate `data/preserved/*` vaults non-destructively and update `PRESERVED.json` hashes."""
    preserved_root = repo_root / "data/preserved"
    preserved_root.mkdir(parents=True, exist_ok=True)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    vault_summaries: list[dict[str, Any]] = []

    for spec in VAULT_SPECS:
        vault_dir = preserved_root / spec.vault_id
        vault_dir.mkdir(parents=True, exist_ok=True)

        sources_map: dict[str, str] = {}
        for rule in spec.copies:
            src = repo_root / rule.src_rel
            dst = vault_dir / rule.dest_name
            if src.is_file():
                sources_map[rule.dest_name] = rule.src_rel
                if not dst.is_file():
                    shutil.copy2(src, dst)

        if spec.vault_id == "p123-envelope-holes-stereo":
            ensure_seed2_sxenv_exports(repo_root, vault_dir)

        receipt_path = vault_dir / "PRESERVED.json"
        existing: dict[str, Any] = {}
        if receipt_path.is_file() and spec.preserve_existing_receipt_fields:
            existing = json.loads(receipt_path.read_text())

        prior_sha = dict(existing.get("sha256", {}))
        # Verify prior hashes before updating receipt so pre-existing corruption never passes silently.
        for fname, expected in prior_sha.items():
            fp = vault_dir / fname
            if not fp.is_file():
                raise FileNotFoundError(f"Previously preserved file missing: {fp}")
            actual = sha256_file(fp)
            if actual != expected:
                raise ValueError(
                    f"Existing preserved artifact hash mismatch for {fp}: {actual} != {expected}"
                )

        # Include every file currently in the vault directory (excluding PRESERVED.json itself).
        artifact_files = sorted(
            f for f in vault_dir.iterdir() if f.is_file() and f.name != "PRESERVED.json"
        )
        if not artifact_files and not existing:
            if vault_dir.is_dir() and not any(vault_dir.iterdir()):
                vault_dir.rmdir()
            continue
        updated_sha: dict[str, str] = {}
        total_bytes = 0
        for fp in artifact_files:
            updated_sha[fp.name] = prior_sha.get(fp.name) or sha256_file(fp)
            total_bytes += fp.stat().st_size

        receipt = dict(existing)
        receipt.setdefault("preserved", today)
        receipt.setdefault("name", spec.name)
        receipt.setdefault("status", spec.status)
        receipt.setdefault("report", spec.report)
        receipt.setdefault("runtime", spec.runtime)
        if sources_map:
            merged_sources = dict(existing.get("sources", {}))
            merged_sources.update(sources_map)
            receipt["sources"] = merged_sources
        receipt["sha256"] = updated_sha

        receipt_changed = (
            not receipt_path.is_file()
            or updated_sha != existing.get("sha256")
            or (sources_map and receipt.get("sources") != existing.get("sources"))
        )
        if receipt_changed:
            was_readonly = receipt_path.is_file() and (receipt_path.stat().st_mode & 0o200 == 0)
            if was_readonly:
                receipt_path.chmod(0o644)
            receipt_path.write_text(json.dumps(receipt, indent=1) + "\n")
            if was_readonly:
                receipt_path.chmod(0o444)
        vault_summaries.append(
            {
                "vault_id": spec.vault_id,
                "name": receipt["name"],
                "file_count": len(updated_sha),
                "total_bytes": total_bytes,
                "receipt": f"data/preserved/{spec.vault_id}/PRESERVED.json",
                "sha256": updated_sha,
            }
        )

    index_payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "vault_count": len(vault_summaries),
        "total_files": sum(v["file_count"] for v in vault_summaries),
        "total_bytes": sum(v["total_bytes"] for v in vault_summaries),
        "vaults": vault_summaries,
    }
    (preserved_root / "CHECKPOINT_INDEX.json").write_text(
        json.dumps(index_payload, indent=2) + "\n"
    )
    return vault_summaries


def _hash_entry(args: tuple[Path, Path, str]) -> dict[str, Any]:
    repo_root, fp, tier = args
    rel = fp.relative_to(repo_root).as_posix()
    return {
        "path": rel,
        "tier": tier,
        "size_bytes": fp.stat().st_size,
        "sha256": sha256_file(fp),
        "is_test_fixture": "tests/fixtures" in rel,
    }


def build_global_manifest(repo_root: Path) -> dict[str, Any]:
    """Scan `data/{preserved,runs,archive}` and emit SHA-256 JSONL manifest + summary JSON."""
    targets: list[tuple[Path, Path, str]] = []
    for tier in ("preserved", "runs", "archive"):
        base = repo_root / "data" / tier
        if not base.is_dir():
            continue
        for fp in sorted(base.rglob("*")):
            if fp.is_file() and fp.suffix.lower() in CHECKPOINT_EXTS:
                targets.append((repo_root, fp, tier))

    records: list[dict[str, Any]] = []
    if targets:
        with ThreadPoolExecutor(max_workers=8) as pool:
            records = list(pool.map(_hash_entry, targets, chunksize=16))
    records.sort(key=lambda r: r["path"])

    archive_dir = repo_root / "data/archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = archive_dir / "CHECKPOINT_MANIFEST.jsonl"
    manifest_bytes = "\n".join(json.dumps(r, sort_keys=True) for r in records)
    manifest_path.write_text((manifest_bytes + "\n") if records else "")

    by_tier: dict[str, dict[str, int]] = {}
    unique_hashes: set[str] = set()
    real_files = 0
    fixture_files = 0
    for rec in records:
        tier_stats = by_tier.setdefault(rec["tier"], {"files": 0, "bytes": 0, "real_files": 0})
        tier_stats["files"] += 1
        tier_stats["bytes"] += int(rec["size_bytes"])
        if rec["is_test_fixture"]:
            fixture_files += 1
        else:
            real_files += 1
            tier_stats["real_files"] += 1
        unique_hashes.add(rec["sha256"])

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "total_files": len(records),
        "real_model_files": real_files,
        "copied_test_fixture_onnx": fixture_files,
        "unique_sha256_count": len(unique_hashes),
        "total_bytes": sum(r["size_bytes"] for r in records),
        "by_tier": by_tier,
        "manifest_path": "data/archive/CHECKPOINT_MANIFEST.jsonl",
        "manifest_sha256": sha256_file(manifest_path),
    }
    (archive_dir / "CHECKPOINT_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def verify_vault(repo_root: Path) -> tuple[bool, list[str]]:
    """Verify every `PRESERVED.json` receipt, un-indexed files, index ledger, and manifest."""
    errors: list[str] = []
    preserved_root = repo_root / "data/preserved"
    if not preserved_root.is_dir():
        return False, [f"Missing directory: {preserved_root}"]

    receipt_files = sorted(preserved_root.glob("*/PRESERVED.json"))
    if not receipt_files:
        errors.append("No PRESERVED.json files found under data/preserved/")

    verified_count = 0
    vault_map: dict[str, dict[str, str]] = {}
    for receipt_path in receipt_files:
        vault_dir = receipt_path.parent
        try:
            receipt = json.loads(receipt_path.read_text())
        except Exception as exc:
            errors.append(f"Invalid JSON in {receipt_path}: {exc}")
            continue
        shas = receipt.get("sha256", {})
        if not shas:
            errors.append(f"Empty sha256 map in {receipt_path}")
        for fname, expected in shas.items():
            fp = vault_dir / fname
            if not fp.is_file():
                errors.append(f"Missing preserved file: {fp}")
                continue
            actual = sha256_file(fp)
            if actual != expected:
                errors.append(f"SHA-256 mismatch for {fp}: expected {expected}, got {actual}")
            else:
                verified_count += 1
        for fp in sorted(vault_dir.iterdir()):
            if (
                fp.is_file()
                and fp.name != "PRESERVED.json"
                and fp.suffix.lower() in CHECKPOINT_EXTS
                and fp.name not in shas
            ):
                errors.append(f"Unindexed checkpoint inside vault {vault_dir.name}: {fp.name}")
        vault_map[vault_dir.name] = shas

    index_path = preserved_root / "CHECKPOINT_INDEX.json"
    if not index_path.is_file():
        errors.append(f"Missing vault index: {index_path}")
    else:
        index = json.loads(index_path.read_text())
        for entry in index.get("vaults", []):
            vid = entry.get("vault_id")
            if vid not in vault_map:
                errors.append(f"Index references missing vault: {vid}")
            elif entry.get("sha256") != vault_map[vid]:
                errors.append(f"CHECKPOINT_INDEX.json mismatch vs PRESERVED.json for {vid}")

    archive_summary = repo_root / "data/archive/CHECKPOINT_SUMMARY.json"
    archive_manifest = repo_root / "data/archive/CHECKPOINT_MANIFEST.jsonl"
    if not archive_summary.is_file() or not archive_manifest.is_file():
        errors.append(
            "Missing CHECKPOINT_MANIFEST.jsonl or CHECKPOINT_SUMMARY.json under data/archive/"
        )
    else:
        summary = json.loads(archive_summary.read_text())
        expected_manifest_sha = summary.get("manifest_sha256")
        actual_manifest_sha = sha256_file(archive_manifest)
        if expected_manifest_sha != actual_manifest_sha:
            errors.append(
                f"CHECKPOINT_MANIFEST.jsonl SHA-256 mismatch: {actual_manifest_sha} != {expected_manifest_sha}"
            )

    if not errors:
        print(
            json.dumps(
                {
                    "verified": True,
                    "vaults": len(receipt_files),
                    "preserved_files_verified": verified_count,
                },
                indent=2,
            )
        )
    else:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
    return not errors, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Archive and verify SoundEx model checkpoints.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root path")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Populate `data/preserved/` milestone vaults and write SHA-256 ledgers",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify all `PRESERVED.json` receipts, vault index, and archive manifest",
    )
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()

    if not args.execute and not args.verify:
        parser.error("Specify --execute and/or --verify")

    if args.execute:
        vaults = sync_vaults(repo_root)
        summary = build_global_manifest(repo_root)
        print(
            json.dumps(
                {
                    "vaults_synced": len(vaults),
                    "preserved_files": sum(v["file_count"] for v in vaults),
                    "global_manifest_summary": summary,
                },
                indent=2,
            )
        )

    if args.verify:
        ok, _ = verify_vault(repo_root)
        return 0 if ok else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
