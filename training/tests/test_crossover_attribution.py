import numpy as np
import pytest

from evaluation.crossover_attribution import (
    STAGES,
    component_arms,
    interference_power,
    ola,
    split_trace,
)


def test_split_matches_activity_and_fused_magnitude_with_native_carrier():
    weights = np.linspace(0, 1, 129, dtype=np.float32)
    observed = np.tile(np.array([0.0, 0.25])[:, None], (1, 129))
    model = np.tile(np.array([-20.0, -0.35])[:, None], (1, 129))
    report = {
        "traces": [
            dict(
                features=observed.ravel(),
                prediction=model.ravel(),
                dsp=[
                    dict(
                        active=active,
                        magnitude_weights=weights if active else np.zeros_like(weights),
                        fused_db=20 * np.log10(1.0 - 0.9 * weights)
                        if active
                        else np.zeros_like(weights),
                    )
                ],
            )
            for active in (False, True)
        ]
    }
    parts, remainder, w, active = split_trace(report)
    a, b = parts[STAGES[0]]
    r, g = parts[STAGES[1]]
    assert w[0].sum() == 0 and active.tolist() == [False, True]
    np.testing.assert_allclose(a[0], r[0])
    np.testing.assert_allclose(g[0], 0)
    np.testing.assert_allclose(np.abs((a + b)[1]), 0.1)
    np.testing.assert_allclose(np.abs((r + g)[1]), 1.0 - 0.9 * weights, atol=6e-8)
    np.testing.assert_allclose(g, b + remainder)
    np.testing.assert_allclose(
        ola([a, b]).sum(-1, keepdims=True), ola([a + b]), rtol=1e-10, atol=1e-13
    )
    report["traces"][0]["dsp"][0]["magnitude_weights"] = weights
    with pytest.raises(ValueError, match="unexpected detector"):
        split_trace(report)


def test_paired_changes_anchor_both_real_endpoints():
    base = np.full((16, 1), 0.4)
    r = np.arange(16, dtype=float)[:, None] * 1e-3
    g = -2 * r
    remainder = np.full_like(r, 1e-6)
    candidate = base + r + g + remainder
    arms, residual = component_arms(base, candidate, r, g)
    np.testing.assert_array_equal(arms["00"], base)
    np.testing.assert_array_equal(arms["11"], candidate)
    np.testing.assert_allclose(residual, remainder)
    np.testing.assert_allclose(arms["10"] + arms["01"], base + candidate)


@pytest.mark.parametrize("rate", [44100, 48000])
def test_interference_energy_can_be_constructive_or_destructive(rate):
    n = 4096
    t = np.arange(n) / n
    wave = np.sin(2 * np.pi * 1000 * t)[:, None]  # A discrete frequency above 8 kHz.
    result = interference_power(wave, wave, rate)
    assert result["summed_hf_power"] == pytest.approx(2)
    assert result["cross_hf_power"] == pytest.approx(1)
    result = interference_power(wave, -wave, rate)
    assert result["summed_hf_power"] == pytest.approx(0)
    assert result["cross_hf_power"] == pytest.approx(-1)
