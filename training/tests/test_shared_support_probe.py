import numpy as np
import torch

from models.losses import build_missing_band_mask
from models.shared_support_probe import (
    DIM,
    amplitude_from_db,
    coordinates,
    eligibility,
    routed_db,
    solve,
)


def test_input_support_matches_native_weights_at_both_rates_and_cutoff_boundaries():
    for rate in (44100, 48000):
        f = torch.arange(129) * rate / 256
        cut = torch.cat([f, f - 500, f + 500]).clamp(0, rate / 2)
        rates = torch.full_like(cut, rate)
        weights = build_missing_band_mask(cut, rates, fft_size=256, crossover_width_hz=1000)[
            :, 0, 0
        ]
        cond = torch.stack((rates / 48000, cut / (rates / 2), torch.ones_like(cut)), -1)
        assert torch.equal(eligibility(cond), (f >= 8000) & (weights < 1))
        cond[:, 2] = 0
        assert not eligibility(cond).any()


def test_gate_limits_causality_and_silent_reference():
    x = torch.linspace(-150, 4, 129).repeat(2, 3, 1)
    parent = x + 6
    cond = torch.tensor([1.0, 0.8, 1.0]).expand(2, 3, 3)
    coef = torch.zeros(DIM)
    mask = eligibility(cond)
    assert torch.equal(routed_db(x, parent, cond, coef), torch.where(mask, x, parent))
    coef[0] = 1
    assert torch.equal(routed_db(x, parent, cond, coef), parent)
    coef[0] = 0.5
    mixed = amplitude_from_db(routed_db(x, parent, cond, coef))
    torch.testing.assert_close(
        mixed[mask], ((amplitude_from_db(x) + amplitude_from_db(parent)) * 0.5)[mask]
    )
    changed = x.clone()
    changed[:, 2] += 20
    assert torch.equal(coordinates(x, cond)[:, :2], coordinates(changed, cond)[:, :2])
    silence = torch.full_like(x, -200)
    assert torch.equal(routed_db(silence, silence, cond, coef), silence)


def test_ridge_recovers_known_signed_amount_with_weak_bins_and_no_role_signal():
    rng = np.random.default_rng(97)
    x = rng.normal(size=(2000, DIM))
    x[:, 0] = 1
    for scale in (1.0, 1e-8):
        delta = rng.normal(size=len(x)) * scale
        design = x * delta[:, None]
        g = design.T @ design
        target = design.T @ (0.7 * delta)
        c = solve(g, target, DIM)
        np.testing.assert_allclose(c, [0.7, *([0.0] * (DIM - 1))], atol=1e-7)
        # Identical inputs, one role requiring the full correction and one zero.
        c = solve(2 * g, design.T @ delta, DIM)
        np.testing.assert_allclose(c, [0.5, *([0.0] * (DIM - 1))], atol=1e-7)
