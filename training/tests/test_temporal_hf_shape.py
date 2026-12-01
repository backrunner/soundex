import pytest
import torch

from models.raw_hf_shape import hf_shape_risk, hf_shape_risks


@pytest.mark.parametrize("rate", [44100, 48000])
def test_reference_changes_and_static_frequency_offset(rate):
    # Integer FFT bins yield stationary magnitudes at all three resolutions.
    time = torch.arange(8192, dtype=torch.float64)
    lo, hi = (0.1 * torch.sin(2 * torch.pi * k * time / 256) for k in (64, 88))
    ref = torch.where(time < 4096, lo, hi)[None].requires_grad_()
    rates = torch.tensor([rate])
    copy = ref.detach().clone().requires_grad_()
    static, temporal = hf_shape_risks(copy, ref, rates)
    assert static.item() == temporal.item() == 0
    temporal.sum().backward()
    assert copy.grad.abs().max() == 0 and ref.grad is None
    offset, stationary = hf_shape_risks(hi[None], lo[None], rates)
    assert offset > 0.99 and stationary < 1e-20
    shifted = torch.where(time < 4608, lo, hi)[None]
    assert hf_shape_risks(shifted, ref, rates)[1] > 1e-3
    zero = torch.zeros_like(ref).requires_grad_()
    missing = hf_shape_risks(zero, ref, rates)[1]
    assert missing > 0 and torch.autograd.grad(missing.sum(), zero)[0].abs().max() == 0
    silent = hf_shape_risks(copy, zero, rates)[1]
    assert silent == 0 and torch.autograd.grad(silent.sum(), copy)[0].abs().max() == 0


@pytest.mark.parametrize("amplitude", [0.15, 1e-8])
def test_temporal_gradient_and_static_parity(amplitude):
    gen = torch.Generator().manual_seed(89)
    x, ref, direction = (
        torch.randn(2, 4096, dtype=torch.float64, generator=gen) * amplitude for _ in range(3)
    )
    rates = torch.tensor([[44100], [48000]])
    x.requires_grad_()
    static, temporal = hf_shape_risks(x, ref, rates)
    assert torch.equal(static, hf_shape_risk(x, ref, rates))
    grad = torch.autograd.grad(temporal.sum(), x)[0]
    eps = 1e-5
    plus, minus = (hf_shape_risks(x + sign * eps * direction, ref, rates)[1] for sign in (1, -1))
    assert temporal.min() > 0 and torch.isfinite(grad).all() and grad.norm() > 0
    torch.testing.assert_close(
        (grad * direction).sum(), ((plus - minus) / (2 * eps)).sum(), rtol=1e-6, atol=1e-14
    )
    with pytest.raises(ValueError):
        hf_shape_risks(x[:, :2559], ref[:, :2559], rates)
