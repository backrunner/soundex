"""Tests for `training/scripts/score_abx_p123.py` using synthetic mock fixtures only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from scripts import score_abx_p123  # noqa: E402


def _mock_key() -> dict:
    return {
        "trial-01": {
            "kind": "abx",
            "category": "stereo",
            "case": "c1",
            "pair": ["reference", "untreated"],
            "a_is": "reference",
            "b_is": "untreated",
            "x_is": "reference",
        },
        "trial-02": {
            "kind": "abx",
            "category": "holes",
            "case": "c2",
            "pair": ["reference", "untreated"],
            "a_is": "untreated",
            "b_is": "reference",
            "x_is": "reference",
        },
        "trial-03": {
            "kind": "closer",
            "category": "stereo",
            "case": "c1",
            "pair": ["new", "untreated"],
            "a_is": "new",
            "b_is": "untreated",
        },
        "trial-04": {
            "kind": "closer",
            "category": "hf",
            "case": "c3",
            "pair": ["new", "envelope_only"],
            "a_is": "envelope_only",
            "b_is": "new",
        },
    }


def test_score_answers_computes_exact_binomial_and_buckets() -> None:
    key = _mock_key()
    answers = {
        "protocol": "soundex-p123-abx-v1",
        "listener": "Synthetic",
        "equipment": "TestRig",
        "answers": {
            "trial-01": {"answer": "A", "confidence": "high", "notes": ""},
            "trial-02": {"answer": "A", "confidence": "low", "notes": "missed"},
            "trial-03": {"answer": "A", "confidence": "high", "notes": "clearer width"},
            "trial-04": {"answer": "B", "confidence": "medium", "notes": ""},
        },
    }
    report = score_abx_p123.score_answers(answers, key)
    assert report["abx_audibility"]["hits"] == 1
    assert report["abx_audibility"]["total"] == 2
    assert report["abx_audibility"]["p_value_two_sided"] == pytest.approx(1.0)
    assert report["closer_new_vs_untreated"]["hits"] == 1
    assert report["closer_new_vs_envelope"]["hits"] == 1
    assert report["by_category"]["stereo"]["hits"] == 2
    assert report["by_category"]["holes"]["hits"] == 0
    assert report["by_confidence"]["high"]["hits"] == 2
    assert report["by_confidence"]["low"]["hits"] == 0


def test_score_answers_rejects_incomplete_submission() -> None:
    key = _mock_key()
    answers = {
        "protocol": "soundex-p123-abx-v1",
        "answers": {"trial-01": {"answer": "A", "confidence": "high", "notes": ""}},
    }
    with pytest.raises(ValueError, match="trial-02"):
        score_abx_p123.score_answers(answers, key)


def test_cli_writes_output_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key_path = tmp_path / "answer-key.json"
    ans_path = tmp_path / "answers.json"
    out_path = tmp_path / "scored.json"
    key_path.write_text(json.dumps(_mock_key()))
    ans_path.write_text(
        json.dumps(
            {
                "protocol": "soundex-p123-abx-v1",
                "answers": {
                    "trial-01": {"answer": "A", "confidence": "high", "notes": ""},
                    "trial-02": {"answer": "B", "confidence": "high", "notes": ""},
                    "trial-03": {"answer": "A", "confidence": "high", "notes": ""},
                    "trial-04": {"answer": "B", "confidence": "high", "notes": ""},
                },
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score_abx_p123.py",
            "--answers",
            str(ans_path),
            "--key",
            str(key_path),
            "--out",
            str(out_path),
        ],
    )
    score_abx_p123.main()
    scored = json.loads(out_path.read_text())
    assert scored["abx_audibility"]["hits"] == 2
    assert scored["abx_audibility"]["p_value_two_sided"] == pytest.approx(0.5)
