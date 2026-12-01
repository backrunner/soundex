"""Analytic controls for P87 stereo overlap, temporal errors and work selection."""

import numpy as np
import pytest

from evaluation.adjacent_overlap import HOP, frame_scores, overlap_halves, powers, reference_frames
from models.fused_spectrum import BURN
from scripts.review_endpoint_transport import positive_flux, wave_metrics
from scripts.run_endpoint_transport import artist, choose


@pytest.mark.parametrize("amplitude", [0.0, 1e-8, 0.2])
def test_clean_frame_alignment_and_pcm_calibration(amplitude):
    rate = 48000
    t = np.arange(180 * HOP) / rate
    wave = amplitude * np.column_stack(
        (np.sin(2 * np.pi * 12000 * t), np.sin(2 * np.pi * 9000 * t))
    )
    reference = reference_frames(wave)
    a, b = overlap_halves(reference)
    native = wave[(BURN - 1) * HOP : -2 * HOP]
    np.testing.assert_allclose((a + b).reshape(2, -1).T, native, rtol=1e-10, atol=1e-16)
    metrics, check = frame_scores(reference, reference, rate, native)
    assert check["rms"] < 1e-14
    assert metrics["magnitude_error_rms"] == 0
    assert metrics["prediction_power"] == pytest.approx(amplitude**2 / 2, rel=1e-12, abs=1e-28)
    assert metrics["sc"] == (None if amplitude == 0 else 0)
    assert metrics["abs_cross_power_error"] == 0
    if amplitude:
        bad = wave[(BURN - 1) * HOP + 1 : -2 * HOP + 1]
        if amplitude > 1e-4:
            with pytest.raises(ValueError, match="reconstruction mismatch"):
                frame_scores(reference, reference, rate, bad)


def test_adjacent_phase_cancellation_at_identical_frame_magnitudes():
    t = np.arange(160 * HOP) / 48000
    reference = reference_frames(np.sin(2 * np.pi * 12000 * t)[:, None])
    rotated = reference.copy()
    rotated[:, ::2] *= -1
    a, b = powers(reference), powers(rotated)
    assert b["self_power"] == pytest.approx(a["self_power"])
    assert b["cross_power"] == pytest.approx(-a["cross_power"])
    assert a["cross_power"] > 0 and b["sum_power"] < a["sum_power"]
    assert b["sum_power"] == pytest.approx(b["self_power"] + b["cross_power"])


def test_positive_flux_preserves_channel_and_event_timeline():
    rate = 44100
    t = np.arange(48000) / rate
    x = np.zeros((len(t), 2))
    x[10000:12000, 0] = np.sin(2 * np.pi * 10000 * t[10000:12000]) * 0.1
    ref = positive_flux(x, rate)
    assert ref[0].max() > 0 and ref[1].max() == 0
    changed = np.roll(x, 2048, axis=0)
    same, _ = wave_metrics(x, x, rate)
    shifted, _ = wave_metrics(changed, x, rate)
    assert same["hf_attack_relative"] == same["hf_attack_error_rms"] == 0
    assert shifted["hf_attack_relative"] > 0 and shifted["hf_spectral_dynamics"] > 0
    zero, _ = wave_metrics(x, np.zeros_like(x), rate)
    assert zero["hf_attack_relative"] is None and zero["hf_attack_error_rms"] > 0


def test_select_different_connected_works_and_fallback_artist():
    def row(source, work):
        return {
            "source_checksum": source,
            "track_id": source,
            "split": "train",
            "held_out": False,
            "split_group": work,
            "corpus": "music_library",
            "source_metadata": {
                "source_review": {
                    "status": "accepted",
                    "commercial_training": True,
                    "audio_sha256": source,
                    "evidence": [{}],
                    "credited_author": "test author",
                },
                "genre": "ambient",
                "decoded_pcm_sha256": source + "-pcm",
                "source_quality": {"channels": 2, "duration_seconds": 60, "sample_rate": 48000},
            },
        }

    rows = {k: row(k, k) for k in ("a", "b", "c")}
    bridge = {"audio_sha256": "a", "work_id": "b"}
    universe = [*rows.values(), bridge]
    selected, _ = choose(rows, universe, 2)
    assert "c" in [r["source_checksum"] for r in selected]
    assert artist(rows["a"]["source_metadata"]) == "test author"
    with pytest.raises(ValueError, match="insufficient"):
        choose(rows, universe, 3)
