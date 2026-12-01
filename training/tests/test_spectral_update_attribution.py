"""Calibrated frame power, role decomposition and copied-moment interventions."""

import copy
import math

import pytest
import torch

from evaluation.spectral_update_attribution import TERMS, direct_scores, finite_step, weighted_terms
from models.fused_spectrum import phase_objective
from scripts.run_spectral_attribution import select_transfer
from tests.test_fused_spectrum import batch_for


@pytest.mark.parametrize("amplitude", [0.2, 2e-5])
def test_direct_frames_measure_pcm_power_and_separate_gain_from_shape(amplitude):
    n = 256
    t = torch.arange(n, dtype=torch.float64)
    signal = amplitude * torch.sin(2 * math.pi * 48 * t / n)
    z = torch.fft.rfft(signal * torch.hann_window(n, dtype=t.dtype))
    y = torch.stack((20 * z.abs().clamp_min(1e-14).log10(), z.angle()))
    y = y[None, :, None].repeat(2, 1, 96, 1)
    pred = y.clone()
    pred[:, 0] += 20 * math.log10(0.5)
    b = {"x": y, "y": y, "rate": torch.full((2, 1), 48000), "identity": torch.tensor([0, 1])}
    pred[:, 0, :89] += 10
    for row in direct_scores(pred, b):
        assert row["hf_reference_power"] == pytest.approx(amplitude**2 / 2, rel=1e-8)
        assert row["hf_signed_power_error"] == pytest.approx(-3 * amplitude**2 / 8, rel=1e-8)
        assert row["hf_sc"] == pytest.approx(0.5, rel=1e-8)
        assert row["hf_shape"] < 1e-8


def test_role_omission_equals_explicit_five_term_gradient():
    b = batch_for(0.01)
    b["identity"] = torch.tensor([False, True])
    y = (b["x"] + 0.02).detach().requires_grad_()
    terms = weighted_terms(y, b)
    canonical = phase_objective(y, b, include_fused=True)
    torch.testing.assert_close(sum(terms.values()), canonical)

    def grad(risk):
        return torch.autograd.grad(risk, y, retain_graph=True)[0]

    full = grad(canonical)
    for key in TERMS:
        torch.testing.assert_close(
            full - grad(terms[key]),
            grad(sum(v for k, v in terms.items() if k != key)),
            rtol=1e-8,
            atol=1e-12,
        )


def test_zero_current_gradient_advances_only_inherited_moments():
    model = torch.nn.Linear(3, 1, bias=False)
    opt = torch.optim.Adam(model.parameters(), lr=1e-5)
    finite_step(model, opt, torch.tensor([0.4, -0.5, 0.6]), 1.0)
    before = copy.deepcopy(opt.state_dict())
    weights = model.weight.detach().clone()
    result = finite_step(model, opt, torch.zeros(3), 0)
    assert result["gradient_norm"] == 0 and not torch.equal(weights, model.weight)
    old = before["state"][0]
    updated = opt.state_dict()["state"][0]
    torch.testing.assert_close(updated["exp_avg"], old["exp_avg"] * 0.9)
    torch.testing.assert_close(updated["exp_avg_sq"], old["exp_avg_sq"] * 0.999)
    assert updated["step"] == old["step"] + 1


def test_transfer_requires_distinct_eligible_music_recordings():
    rows = {str(i): {"source_checksum": str(i // 2), "corpus": "music_library"} for i in range(50)}
    rows["0"]["corpus"] = "speech_library"
    specs = [{"row_id": k} for k in rows]
    bank = {"851": {"fresh": [[]] * 4 + [specs[i : i + 5] for i in range(0, 50, 5)]}}
    allowed = set(rows) - {"1"}
    groups = select_transfer(bank, allowed, rows)
    ids = [s["row_id"] for g in groups for s in g]
    assert [len(g) for g in groups] == [5] * 4
    assert len({rows[k]["source_checksum"] for k in ids}) == 20
    assert not {"0", "1"} & set(ids)
    with pytest.raises(ValueError, match="insufficient"):
        select_transfer(bank, set(ids[:-1]), rows)
