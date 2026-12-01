import pytest
import torch

from models.fused_spectrum import WARMUP
from models.localized_fidelity import clean_errors, localized_bins


def test_localized_grid_uses_physical_rate_activity_and_warmup():
    rates = torch.tensor([44100, 48000])
    active = torch.ones((2, WARMUP + 3), dtype=torch.bool)
    active[:, -1] = False
    w = torch.zeros(2, 1, WARMUP + 3, 129)
    w[..., 100] = 0.25
    w[..., 101] = 1
    mask = localized_bins(w, active, rates)
    assert not mask[:, :WARMUP].any() and not mask[:, -1].any()
    assert not mask[0, WARMUP, 46] and mask[0, WARMUP, 47]
    assert not mask[1, WARMUP, 42] and mask[1, WARMUP, 43]
    assert mask[:, WARMUP, 100].all() and not mask[:, WARMUP, 101].any()


@pytest.mark.parametrize("amplitude", (0.1, 1e-8))
def test_clean_rms_finite_difference_reference_and_silence(amplitude):
    g = torch.Generator().manual_seed(96)
    x, y, direction = [
        amplitude * torch.randn(2, 18432, dtype=torch.double, generator=g) for _ in range(3)
    ]
    rates = torch.tensor([48000, 44100])
    x.requires_grad_()
    y.requires_grad_()
    mag, pcm = clean_errors(x, y, rates)
    torch.testing.assert_close(pcm, (x - y).square().mean(1).sqrt())
    grad, target_grad = torch.autograd.grad((mag + pcm).mean(), (x, y), allow_unused=True)
    assert target_grad is None

    def risk(v):
        return sum(clean_errors(v, y, rates)).mean()

    eps = 1e-5
    torch.testing.assert_close(
        (grad * direction).sum(),
        (risk(x + eps * direction) - risk(x - eps * direction)) / (2 * eps),
        rtol=4e-4,
        atol=1e-13,
    )
    for ref in (x.detach(), torch.zeros_like(x)):
        probe = ref.clone().requires_grad_()
        loss = sum(clean_errors(probe, ref, rates)).mean()
        assert loss.item() == 0 and torch.autograd.grad(loss, probe)[0].count_nonzero() == 0
