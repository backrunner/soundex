"""Coverage of registered subsets and preservation of overlapping metric names."""

import numpy as np
import pytest

from scripts.review_schedule_replication import CODECS, score, select_cases


def test_registered_stereo_subset_has_every_codec_once_per_source():
    sources = [{"audio_sha256": name} for name in ("a", "b", "c")]
    cases = [
        {"source": s["audio_sha256"], "source_index": i, "excerpt": e, "codec": codec}
        for i, s in enumerate(sources)
        for e in range(2)
        for codec in (*CODECS, "identity")
    ]
    chosen = select_cases(cases, sources)
    assert [x["excerpt"] for x in chosen] == [0] * 4 + [1] * 4 + [0] * 4
    with pytest.raises(ValueError, match="incomplete"):
        select_cases([*chosen[:-1], chosen[0]], sources)


def test_metric_names_preserve_both_rulers_at_the_original_reference():
    wave = np.random.default_rng(85).normal(0, 0.1, (20000, 2))
    metrics, resolutions = score(wave, wave, 48000, {"mr": 0.0, "band8000_envelope": 1.5})
    assert metrics["band8000_envelope"] == 0 and metrics["historical_band8000_envelope"] == 1.5
    assert metrics["hf_sc"] == metrics["hf_spectral_dynamics"] == metrics["full_pcm_error_rms"] == 0
    assert set(resolutions) == {"512", "2048", "8192"}
