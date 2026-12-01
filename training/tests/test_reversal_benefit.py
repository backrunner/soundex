import numpy as np
import pytest
import torch

from models.reversal_benefit import FULL, INSTANT, BenefitHead, counterfactual, lower_partials
from models.shared_support_probe import amplitude_from_db, eligibility


def test_harmonic_centers_interpolate_and_offset_uses_distinct_bins():
    db = torch.full((1, 1, 129), -40.0)
    db[..., 24] = -20
    band = lower_partials(db, 0)
    assert band.shape == (1, 1, 129, 6)
    assert band[0, 0, 96, 0] == -1
    assert band[0, 0, 96, 3] == 1
    assert band[0, 0, 98, 0] == -1.5
    assert lower_partials(db, 2)[0, 0, 96, 0] == -2
    ramp = torch.arange(129, dtype=torch.double).reshape(1, 1, 129)
    np.testing.assert_allclose(lower_partials(ramp, 0)[0, 0, 96, :3], [24 / 20, 19.2 / 20, 16 / 20])
    np.testing.assert_allclose(lower_partials(ramp, 0)[0, 0, 96, 3:], 0, atol=1e-15)


@pytest.mark.parametrize("level", [-38.0, -132.0, -200.0])
def test_exact_follow_and_physically_bounded_reverse(level):
    obs = torch.full((2, 2, 1, 129), level, dtype=torch.double)
    follow = obs.clone()
    follow[0, 0] += 12
    follow[1, 0] -= 3
    cond = torch.tensor([[[1.0, 0.8, 1.0]]], dtype=torch.double).expand(2, -1, -1)
    mask = eligibility(cond)
    mem = torch.zeros(2, 130, dtype=torch.double)
    for margin in (0.0, -1.0, 1.0):
        co = torch.zeros(FULL, dtype=torch.double)
        co[0] = margin
        pred, updated = BenefitHead(co, "current")(obs, cond, follow, mem)
        assert torch.equal(updated[:, :-1], obs[:, 0, 0])
        assert torch.equal(pred[:, 1], follow[:, 1])
        assert torch.equal(pred[:, 0][~mask], follow[:, 0][~mask])
        if margin <= 0:
            assert torch.equal(pred, follow)
        else:
            a = amplitude_from_db(obs[:, 0])
            b = amplitude_from_db(follow[:, 0])
            v = amplitude_from_db(pred[:, 0])
            target = torch.clamp(2 * a - b, min=1e-10, max=1e5)
            torch.testing.assert_close(v[mask], target[mask], atol=1e-18, rtol=1e-12)
            assert torch.all((v - a).abs()[mask] <= (b - a).abs()[mask] + 1e-18)


def test_payoff_reference_and_weak_derivative():
    f = torch.tensor([0.0, 1e-10, -0.02], dtype=torch.double)
    v = torch.tensor([0.0, -5e-11, 0.02], dtype=torch.double)
    torch.testing.assert_close(counterfactual(f, v, f), -((f - v) ** 2))
    torch.testing.assert_close(counterfactual(f, v, v), (f - v) ** 2)
    y = torch.tensor([0.0, 1e-10, 0.031], dtype=torch.double, requires_grad=True)
    payoff = counterfactual(f, v, y)
    torch.testing.assert_close(payoff, (f - y) ** 2 - (v - y) ** 2, atol=1e-25, rtol=1e-12)
    grad = torch.autograd.grad(payoff.sum(), y)[0]
    fd = (counterfactual(f, v, y + 1e-8) - counterfactual(f, v, y - 1e-8)) / (2e-8)
    torch.testing.assert_close(grad, fd, atol=1e-12, rtol=1e-8)


def test_history_belongs_to_its_channel_and_inactive_hops_advance():
    co = torch.zeros(FULL)
    co[0] = -0.1
    co[INSTANT] = 1
    head = BenefitHead(co, "harmonic")
    repeated = BenefitHead(co, "repeated")
    cur = torch.full((2, 2, 1, 129), -40.0)
    prev = cur.clone()
    prev[0, 0, :, 24] -= 20
    prev[1, 0, :, 24] += 20
    prop = cur.clone()
    prop[:, 0] += 1
    cond = torch.tensor([[[1.0, 0.8, 0.0]]]).expand(2, -1, -1).clone()
    empty = torch.zeros(2, 130)
    held, state = head(prev, cond, prop, empty)
    assert torch.equal(held, prop)
    cond[..., 2] = 1
    actual, _ = head(cur, cond, prop, state)
    same, _ = repeated(cur, cond, prop, state)
    reset, _ = head(cur, cond, prop, empty)
    assert actual[0, 0, 0, 96] < cur[0, 0, 0, 96]
    assert actual[1, 0, 0, 96] == prop[1, 0, 0, 96]
    assert torch.equal(same, prop) and torch.equal(reset, prop)
