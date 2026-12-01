import numpy as np
import pytest

from scripts.audit_signed_budget import constrained


def test_signed_budget_binds_and_refits_at_matched_clean_power():
    total = np.diag([4.0, 3.0])
    target = np.array([1.0, 2.0])
    clean = np.diag([1.0, 0.02])
    penalized = total + np.diag([0.0, 3e-6])
    free, multiplier = constrained(total, target, clean, 1.0)
    assert multiplier == 0
    np.testing.assert_allclose(penalized @ free, target)
    budget = 0.01
    coef, multiplier = constrained(total, target, clean, budget)
    assert multiplier > 0
    assert coef @ clean @ coef == pytest.approx(budget)
    np.testing.assert_allclose((penalized + multiplier * clean) @ coef, target)
    radial = free * np.sqrt(budget / (free @ clean @ free))
    assert radial @ clean @ radial == pytest.approx(budget)
    assert (
        coef @ penalized @ coef - 2 * target @ coef
        < radial @ penalized @ radial - 2 * target @ radial
    )
