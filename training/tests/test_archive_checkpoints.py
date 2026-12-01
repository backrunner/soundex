"""Tests for `training/scripts/archive_checkpoints.py` using synthetic isolated vaults."""

from __future__ import annotations

import json
import sys
from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from scripts import archive_checkpoints  # noqa: E402


def _make_fake_repo(root: Path) -> None:
    # Existing preserved folder must stay untouched and verify cleanly.
    p107 = root / "data/preserved/p107-best-p74-20261013-magnitude"
    p107.mkdir(parents=True, exist_ok=True)
    for fname in (
        "endpoint.pth",
        "diagnostic.onnx",
        "export-report.json",
        "soundex-context-replay",
    ):
        (p107 / fname).write_bytes(f"mock-{fname}".encode())
    (p107 / "PRESERVED.json").write_text(
        json.dumps(
            {
                "preserved": "2026-11-22",
                "name": "p74-20261013-magnitude",
                "sha256": {
                    fname: archive_checkpoints.sha256_file(p107 / fname)
                    for fname in (
                        "endpoint.pth",
                        "diagnostic.onnx",
                        "export-report.json",
                        "soundex-context-replay",
                    )
                },
            }
        )
    )

    # Create a few source runs referenced by VAULT_SPECS.
    for rel in (
        "data/runs/envelope-predictor-p108-20261122/training/band-1/endpoint.pth",
        "data/runs/stereo-ms-p121-20261201/training/stereo-1/endpoint.pth",
        "data/archive/runs/p01-p53-early/sample/best.pth",
    ):
        fp = root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(f"payload:{rel}".encode())


def test_sync_and_verify_detects_corruption(tmp_path: Path) -> None:
    _make_fake_repo(tmp_path)

    p107_receipt = tmp_path / "data/preserved/p107-best-p74-20261013-magnitude/PRESERVED.json"
    p107_receipt.chmod(0o444)

    vaults = archive_checkpoints.sync_vaults(tmp_path)
    assert len(vaults) == 3

    copied = tmp_path / "data/preserved/p121-stereo-ms-predictor/p121-stereo-1.pth"
    assert copied.is_file()
    assert (tmp_path / "data/preserved/CHECKPOINT_INDEX.json").is_file()

    summary = archive_checkpoints.build_global_manifest(tmp_path)
    assert summary["total_files"] == 7
    assert (tmp_path / "data/archive/CHECKPOINT_MANIFEST.jsonl").is_file()
    assert (tmp_path / "data/archive/CHECKPOINT_SUMMARY.json").is_file()

    ok, errors = archive_checkpoints.verify_vault(tmp_path)
    assert ok and errors == []

    # Corrupting one preserved file must cause verify_vault to fail immediately.
    copied.write_bytes(b"corrupted")
    ok_bad, bad_errors = archive_checkpoints.verify_vault(tmp_path)
    assert not ok_bad
    assert any("SHA-256 mismatch" in e for e in bad_errors)
