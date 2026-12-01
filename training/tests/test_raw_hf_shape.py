"""Analytic controls for P88 before any paired training updates."""

import pytest
import torch

from models.raw_hf_shape import hf_shape_risk


@pytest.mark.parametrize("rate", [44100, 48000])
def test_frequency_redistribution_gain_and_reference(rate):
    time = torch.arange(6144, dtype=torch.float64) / rate
    reference = (0.1 * torch.sin(2 * torch.pi * 10000 * time))[None].requires_grad_()
    other = (0.1 * torch.sin(2 * torch.pi * 14500 * time))[None]
    rates = torch.tensor([rate])
    correct = reference.detach().clone().requires_grad_()
    zero = hf_shape_risk(correct, reference, rates)
    zero.sum().backward()
    assert zero.item() == 0 and correct.grad.abs().max() == 0 and reference.grad is None
    shifted = hf_shape_risk(other, reference, rates).item()
    assert shifted > 0.9 and hf_shape_risk(0.65 * reference, reference, rates).item() < 0.001
    missing = torch.zeros_like(correct).requires_grad_()
    risk = hf_shape_risk(missing, reference, rates)
    risk.sum().backward()
    assert risk.item() > 0.9 and missing.grad.abs().max() == 0
    silent_ref = hf_shape_risk(other, torch.zeros_like(reference), rates)
    assert silent_ref.item() == 0


@pytest.mark.parametrize("amp", [1e-8, 0.15])
def test_weak_band_and_directional_finite_difference(amp):
    gen = torch.Generator().manual_seed(88)
    ref, wave, direction = (
        torch.randn(2, 4096, dtype=torch.float64, generator=gen) * amp for _ in range(3)
    )
    rates = torch.tensor([[44100], [48000]])
    wave.requires_grad_()
    per = hf_shape_risk(wave, ref, rates)
    grad = torch.autograd.grad(per.sum(), wave)[0]
    eps = 1e-5
    fd = (
        hf_shape_risk(wave + eps * direction, ref, rates)
        - hf_shape_risk(wave - eps * direction, ref, rates)
    ).sum() / (2 * eps)
    assert per.min() > 0 and torch.isfinite(grad).all() and grad.norm() > 0
    torch.testing.assert_close((grad * direction).sum(), fd, rtol=1e-6, atol=1e-14)
    perm = torch.tensor([1, 0])
    torch.testing.assert_close(hf_shape_risk(wave[perm], ref[perm], rates[perm]), per[perm])
