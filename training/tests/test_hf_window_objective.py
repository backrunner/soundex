import numpy as np
import pytest
import torch

from evaluation.restoration_panel import panel
from models.hf_level_change import hf_change_risks
from models.hf_window_objective import ARMS, window_level_risk


@pytest.mark.parametrize("amplitude", [1e-8, 0.09])
def test_window_risks_original_reference_derivatives_and_native_units(amplitude):
    gen = torch.Generator().manual_seed(92)
    rates = torch.tensor([44100, 48000])
    x, y, d = [
        torch.randn(2, 22000, generator=gen, dtype=torch.float64) * amplitude for _ in range(3)
    ]
    x.requires_grad_()
    y.requires_grad_()
    eps = 1e-5
    for arm in ARMS:
        z = window_level_risk(x, y, rates, arm)
        g, target_grad = torch.autograd.grad(z.sum(), (x, y), allow_unused=True)
        assert target_grad is None and g.norm() > 0
        a, b = [window_level_risk(x + sign * eps * d, y, rates, arm) for sign in (1, -1)]
        torch.testing.assert_close((g * d).sum(), (a - b).sum() / (2 * eps), rtol=3e-5, atol=1e-13)
        for ref in (y, torch.zeros_like(y)):
            match = ref.detach().clone().requires_grad_()
            loss = window_level_risk(match, ref, rates, arm)
            assert (loss == 0).all() and torch.autograd.grad(loss.sum(), match)[
                0
            ].count_nonzero() == 0
        spurious = window_level_risk(x, torch.zeros_like(y), rates, arm)
        assert (spurious > 0).all() and torch.isfinite(
            torch.autograd.grad(spurious.sum(), x)[0]
        ).all()
        if arm == "fused":
            torch.testing.assert_close(z, hf_change_risks(x, y, rates)[0], rtol=1e-10, atol=1e-15)
        if arm == "long_absolute":
            expected = [
                panel(a[:, None], b[:, None], rate)["metrics"]["hf_dynamics_error_rms"]
                for a, b, rate in zip(
                    x.detach().numpy(), y.detach().numpy(), rates.tolist(), strict=True
                )
            ]
            np.testing.assert_allclose(z.detach().numpy(), expected, rtol=1e-10, atol=1e-16)


def test_long_window_requires_two_unpadded_frames():
    x = torch.zeros(1, 10239)
    with pytest.raises(ValueError):
        window_level_risk(x, x, torch.tensor([48000]), "long_absolute")


def test_factor_interaction_pairs_recordings_and_retains_undefined():
    from evaluation.restoration_evidence import strict_paired_recordings
    from scripts.review_window_factorial import factor_effects

    values = {
        "fused": [0, 10, None],
        "short_absolute": [1, 9, 2],
        "long_normalized": [3, 11, 3],
        "long_absolute": [6, 12, 5],
    }
    rows = [
        dict(path=arm, case=str(i), source=str(i), scores={"m": v})
        for arm, vs in values.items()
        for i, v in enumerate(vs)
    ]
    pairs = {
        a + "-vs-" + b: strict_paired_recordings(rows, a, b)
        for a, b in (
            ("long_normalized", "fused"),
            ("long_absolute", "short_absolute"),
            ("short_absolute", "fused"),
            ("long_absolute", "long_normalized"),
        )
    }
    result = factor_effects(pairs)["m"]
    for k, expected in (
        ("long_minus_short", [4, 2]),
        ("absolute_minus_normalized", [2, 0]),
        ("interaction", [2, 2]),
    ):
        assert result[k]["undefined_sources"] == ["2"]
        assert list(result[k]["source_deltas"].values()) == expected


def test_units_calibrated_once_per_schedule():
    from scripts.run_window_factorial import coefficients

    c = dict(schedules={"a": None, "b": None}, origins={"p": None, "q": None})
    measured = {
        f"{s}/{p}/{i:02d}": {
            "norms": {"train_normalized": 2.0, "train_absolute": 1.0 if s == "a" else 4.0}
        }
        for s in c["schedules"]
        for p in c["origins"]
        for i in range(32)
    }
    w = coefficients(measured, c)
    assert w["a"]["weights"]["short_absolute"] == w["a"]["weights"]["long_absolute"] == 0.125
    assert w["b"]["weights"]["short_absolute"] == 0.03125
    assert w["a"]["weights"]["fused"] == w["a"]["weights"]["long_normalized"] == 0.0625
    del measured["a/p/01"]
    with pytest.raises(ValueError):
        coefficients(measured, c)
