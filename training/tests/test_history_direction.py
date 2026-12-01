import numpy as np
import pytest
import torch

from models.editable_change import calibrated_magnitude
from models.history_direction import HistoryDirection, direction_db, direction_features, grid_amount
from models.shared_support_probe import coordinates, eligibility


@pytest.mark.parametrize("level", [-36.0, -116.0])
def test_sign_only_preserves_amount_for_both_roles(level):
    current = torch.full((2, 1, 129), level, dtype=torch.double)
    current[1] -= 13
    parent = current + 3
    cond = torch.tensor([[[1.0, 0.8, 1]], [[44100 / 48000, 0.8, 1]]], dtype=torch.double)
    budget = torch.zeros(16, dtype=torch.double)
    budget[0] = 0.75
    x = coordinates(current, cond)
    residual = calibrated_magnitude(parent) - calibrated_magnitude(current)
    amount = grid_amount(x.numpy(), residual.numpy(), budget.numpy())
    selected = eligibility(cond)
    for direction in (-1.0, 1.0):
        coef = torch.zeros(12, dtype=torch.double)
        coef[0] = direction
        out = direction_db(current, current, parent, cond, budget, coef)
        delta = calibrated_magnitude(out) - calibrated_magnitude(current)
        np.testing.assert_allclose(
            delta[selected].numpy(), direction * amount[selected], atol=1e-18, rtol=1e-9
        )
        assert torch.equal(out[~selected], parent[~selected])
    assert torch.count_nonzero(direction_features(current, current, cond)[..., 8:]) == 0


class FixedParent(torch.nn.Module):
    state_size = 2

    def forward(self, features, context, condition, state):
        return torch.stack((features[:, 0] + 3, features[:, 1]), 1), state + 1


def test_channel_history_clock_reset_and_repeated_hop():
    budget = torch.zeros(16)
    budget[0] = 0.5
    co = torch.zeros(12)
    co[10] = 1  # full-frame level change
    model = HistoryDirection(FixedParent(), budget, co, real_history=True)
    repeated = HistoryDirection(FixedParent(), budget, co, real_history=False)
    state = torch.zeros(2, 132)
    cond = torch.tensor([[[1.0, 0.85, 1.0]]]).expand(2, -1, -1).clone()
    input = torch.full((2, 2, 1, 129), -50.0)
    prior = input.clone()
    prior[0, 0] -= 15
    prior[1, 0] += 15
    cond[..., 2] = 0
    _, state = model(prior, None, cond, state)
    cond[..., 2] = 1
    actual, updated = model(input, None, cond, state)
    same, _ = repeated(input, None, cond, state)
    mask = eligibility(cond)
    assert torch.equal(actual[0], same[0])
    assert torch.all(actual[1, 0][mask[1]] < input[1, 0][mask[1]])
    assert torch.all(same[1, 0][mask[1]] > input[1, 0][mask[1]])
    assert torch.equal(updated[:, :2], torch.full((2, 2), 2))
    reset, _ = model(input, None, cond, torch.zeros_like(state))
    assert torch.equal(reset, same)
    quiet = torch.full_like(input, -200)
    silent, _ = model(quiet, None, cond, state)
    assert torch.equal(silent[:, 0][mask], quiet[:, 0][mask])


def test_near_cancelling_negative_correction_preserves_weak_amplitude():
    current = torch.full((1, 1, 129), -35.0)
    parent = current + 6.0206
    budget = torch.zeros(16)
    budget[0] = 0.99999
    sign = torch.zeros(12)
    sign[0] = -1
    cond = torch.tensor([[[1.0, 0.75, 1.0]]])
    out = direction_db(current, current, parent, cond, budget, sign)
    a, b = 10.0 ** (current.double() / 20), 10.0 ** (parent.double() / 20)
    ref = 20 * torch.log10(a - budget[0].double() * (b - a))
    mask = eligibility(cond)
    assert torch.all(ref[mask] < -130)
    torch.testing.assert_close(out[mask], ref[mask].float(), atol=2e-5, rtol=0)
