import numpy as np
import pytest
import torch

from models.shared_support_probe import amplitude_from_db, coordinates, eligibility, solve
from models.signed_correction import applied_change, correction_db


@pytest.mark.parametrize("level", [-25.0, -118.0])
def test_reversal_amplification_and_new_component_match_calibrated_grid(level):
    obs = torch.full((1, 1, 129), level)
    parent = obs + 3.0
    cond = torch.tensor([[[1.0, 0.85, 1.0]]])
    x = coordinates(obs, cond).numpy().reshape(1, -1, 8)
    cal = np.full(129, np.sqrt(2 / (256 * 96)))
    cal[[0, -1]] = np.sqrt(1 / (256 * 96))
    delta = ((amplitude_from_db(parent) - amplitude_from_db(obs)).numpy() * cal).reshape(1, -1)
    m = eligibility(cond).flatten().numpy()
    for gain, addition in ((-1.0, 0.0), (2.0, 0.0), (1.0, 0.25), (0.0, -2.0), (0.0, 0.0)):
        coef = torch.zeros(16)
        coef[0] = gain
        coef[8] = addition
        for bounded in (False, True):
            pred = correction_db(obs, parent, cond, coef, bounded=bounded)
            measured = ((amplitude_from_db(pred) - amplitude_from_db(obs)).numpy() * cal).reshape(
                1, -1
            )
            wanted = applied_change(x, delta, coef.numpy(), bounded=bounded)
            np.testing.assert_allclose(
                measured[:, m], wanted[:, m], atol=1e-14 if level < -100 else 1e-9, rtol=1e-4
            )
            assert torch.equal(pred.flatten()[~m], parent.flatten()[~m])
    coef = torch.zeros(16)
    coef[8] = 0.5
    assert torch.all(
        correction_db(obs, obs, cond, coef, bounded=False).flatten()[m] > obs.flatten()[m]
    )


def test_zero_input_and_directional_derivative():
    cond = torch.tensor([[[1.0, 0.85, 1.0]]], dtype=torch.double)
    coef = torch.zeros(16, dtype=torch.double)
    coef[8] = 0.25
    quiet = torch.full((1, 1, 129), -200.0, dtype=torch.double)
    assert torch.equal(correction_db(quiet, quiet, cond, coef, bounded=False), quiet)
    obs = quiet + 160
    coef.requires_grad_()

    def loss(v):
        return amplitude_from_db(correction_db(obs, obs, cond, v, bounded=False)).square().sum()

    grad = torch.autograd.grad(loss(coef), coef)[0]
    dir = torch.zeros_like(coef)
    dir[8] = 1
    torch.testing.assert_close(grad[8], (loss(coef + dir * 1e-5) - loss(coef - dir * 1e-5)) / 2e-5)
    z = np.random.default_rng(98).normal(size=(160, 16))
    assert np.array_equal(solve(z.T @ z, np.zeros(16), 16), np.zeros(16))
