import itertools

import numpy as np
import pytest
import torch

from models.bin_action import BinActionHead, action_indices, predictors
from models.shared_support_probe import eligibility


def test_target_action_is_direct_original_magnitude_minimum_and_clean_bound():
    rng = np.random.default_rng(102)
    a = torch.tensor(10 ** rng.uniform(-10, 4, 1000), dtype=torch.float64)
    p = torch.tensor(10 ** rng.uniform(-10, 4, 1000), dtype=torch.float64)
    f = p - a
    v = (2 * a - p).clamp(1e-10, 1e5) - a
    y = torch.tensor(10 ** rng.uniform(-10, 4, 1000), dtype=torch.float64) - a
    costs = torch.stack(((f - y).abs(), y.abs(), (v - y).abs()))
    for arm, n in (("two", 2), ("three", 3)):
        torch.testing.assert_close(action_indices(y, f, v, arm), costs[:n].argmin(0))
        assert (action_indices(torch.zeros_like(y), f, v, arm)[f != 0] == 1).all()
    assert (v.abs() <= f.abs() + 2e-12).all()
    assert (
        action_indices(
            torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]), "three"
        ).item()
        == 0
    )


@pytest.mark.parametrize("level", [-200.0, -110.0, -35.0])
def test_physical_margin_surrogate_gradient_and_reference(level):
    # Regressing normalized residual under width*q is the pairwise gain loss
    # up to a factor of four, also when the physically opposite action clips.
    a = torch.tensor(10 ** (level / 20), dtype=torch.float64)
    f = a * 0.8
    v = (a - f).clamp_min(1e-10) - a
    q = a + f.abs() + 1e-9
    for choices in ((f, torch.zeros_like(a)), (f, torch.zeros_like(a), v)):
        y = -0.3 * a
        estimate = torch.tensor(0.18, dtype=torch.float64, requires_grad=True)

        def risk(z, choices=choices, y=y):
            result = 0.0
            for u, w in itertools.combinations(choices, 2):
                gap = (u - w).abs() * q
                if gap:
                    # Stable normalized difference of the two physical squared errors.
                    ref = (u - w).sign() * (u + w - 2 * y) / q
                    prediction = (u - w).sign() * ((u + w) / q - 2 * z)
                    result = result + gap * (prediction - ref).square()
            return result

        loss = risk(estimate)
        loss.backward()
        step = 1e-5
        diff = (risk(estimate.detach() + step) - risk(estimate.detach() - step)) / (2 * step)
        torch.testing.assert_close(estimate.grad, diff, rtol=1e-7, atol=1e-32)
        width = (choices[0] - choices[-1]).abs()
        factor = 4 if len(choices) == 2 else 8
        torch.testing.assert_close(
            loss.detach(),
            factor * width * q * (estimate.detach() - y / q).square(),
            rtol=1e-12,
            atol=1e-34,
        )
        assert risk(y / q) < 1e-28


def test_physical_channels_use_only_their_own_history_and_keep_phase():
    torch.manual_seed(102)
    head = BinActionHead("three")
    obs = torch.rand(2, 2, 1, 129) * 10 - 50
    proposal = obs.clone()
    proposal[:, 0] += 2
    cond = torch.tensor([[[1.0, 0.78, 1.0]], [[0.91875, 0.85, 1.0]]])
    mem = torch.rand(2, 130)
    output, nxt = head(obs, cond, proposal, mem)
    for ch in range(2):
        one, _ = head(obs[ch : ch + 1], cond[ch : ch + 1], proposal[ch : ch + 1], mem[ch : ch + 1])
        torch.testing.assert_close(one, output[ch : ch + 1])
    torch.testing.assert_close(output[:, 1], proposal[:, 1])
    mask = eligibility(cond)
    torch.testing.assert_close(output[:, 0][~mask], proposal[:, 0][~mask])
    torch.testing.assert_close(nxt[:, :129], obs[:, 0, 0])
    inactive = cond.clone()
    inactive[..., 2] = 0
    silent = obs.clone()
    silent[:, 0] = -200
    out, state = head(silent, inactive, proposal, nxt)
    torch.testing.assert_close(out, proposal)
    torch.testing.assert_close(state[:, :129], silent[:, 0, 0])
    x, f, v, q = predictors(silent, silent, silent[:, 0], inactive)
    assert torch.isfinite(x).all() and (q > 0).all() and (f == 0).all() and (v == 0).all()
