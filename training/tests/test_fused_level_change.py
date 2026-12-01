import pytest
import torch

from models.hf_level_change import hf_change_risks
from scripts import run_fused_level_change as study


@pytest.mark.parametrize("rate", [44100, 48000])
def test_fused_placement_gradient_and_clean_target(monkeypatch, rate):
    frames = 132
    gen = torch.Generator().manual_seed(91)
    features = torch.randn(1, 2, frames, 129, dtype=torch.float64, generator=gen)
    features[:, 0] -= 8
    offset = torch.zeros_like(features)
    offset[:, 0, ::2, 71:] = 4
    offset[:, 0, 1::2, 71:] = -3
    ctx = torch.tensor([0, 1])
    mask = torch.zeros(2, 1, frames, 129, dtype=torch.float64)
    mask[..., 71:] = 0.75
    clean = torch.randn(2, frames * 128, dtype=torch.float64, generator=gen) * 0.02
    clean[0, -300] = 1.1
    batch = dict(
        identity=torch.tensor([False, True]),
        rate=torch.full((2,), rate),
        active=torch.ones(2, frames, dtype=torch.bool),
        cutoff=torch.full((2,), 8000),
        mask=mask,
        dry=torch.zeros_like(clean),
        clean_wave=clean.requires_grad_(),
    )

    def predict(scale, view, selected):
        assert selected.tolist() == [0]
        return view["x"] + offset * scale, None

    monkeypatch.setattr(study, "predict_budget", predict)

    def losses(scale):
        raw, final, target, rates = study.placed_waves(scale, batch, ctx, features)
        assert target.max() > 0.95 and not target.requires_grad
        return [hf_change_risks(x, target, rates)[0].sum() for x in (raw, final)]

    scale = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    eps = 1e-5
    risks, plus, minus = losses(scale), losses(scale + eps), losses(scale - eps)
    gradients = []
    for term, hi, lo in zip(risks, plus, minus, strict=True):
        derivative = torch.autograd.grad(term, scale, retain_graph=True)[0]
        gradients.append(derivative)
        torch.testing.assert_close(derivative, (hi - lo) / (2 * eps), rtol=1e-5, atol=1e-10)
        assert derivative.abs() > 1e-8
    assert not torch.isclose(*gradients)
    batch["active"].zero_()
    raw, bypass = losses(scale)
    torch.testing.assert_close(raw, risks[0])
    assert torch.autograd.grad(bypass, scale)[0] == 0
