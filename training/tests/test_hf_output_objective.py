import numpy as np
import pytest
import torch

from evaluation.hf_level_change import change_components
from evaluation.restoration_panel import panel
from models.hf_output_objective import hf_output_risks


@pytest.mark.parametrize("amplitude", (0.05, 1e-8))
def test_hf_output_risks_match_waveform_rulers_and_directional_gradients(amplitude):
    generator = torch.Generator().manual_seed(94)
    a, b, d = [
        torch.randn(2, 21248, generator=generator, dtype=torch.double) * amplitude for _ in range(3)
    ]
    a.requires_grad_()
    b.requires_grad_()
    rates = torch.tensor([44100, 48000])
    magnitude, movement = hf_output_risks(a, b, rates)
    for index, rate in enumerate(rates.tolist()):
        wave, ref = [w[index].detach().numpy()[:, None] for w in (a, b)]
        expected = panel(wave, ref, rate)["metrics"]["hf_magnitude_error_rms"]
        power = change_components(wave, ref, rate)[0]["shape_change_power"]
        np.testing.assert_allclose(
            [float(magnitude[index].detach()), float(movement[index].detach())],
            [expected, power**0.5],
            rtol=1e-12,
            atol=1e-17,
        )

    eps = 1e-5
    plus = hf_output_risks(a + eps * d, b, rates)
    minus = hf_output_risks(a - eps * d, b, rates)
    for risk, p, m in zip((magnitude, movement), plus, minus, strict=True):
        grad, target_grad = torch.autograd.grad(
            risk.sum(), (a, b), allow_unused=True, retain_graph=True
        )
        assert target_grad is None and grad.isfinite().all() and grad.norm() > 0
        torch.testing.assert_close(
            (grad * d).sum(), (p - m).sum() / (2 * eps), rtol=4e-4, atol=1e-13
        )


def test_hf_output_risks_exact_reference_silence_and_missing_hf():
    generator = torch.Generator().manual_seed(94)
    noise = torch.randn(2, 21248, generator=generator, dtype=torch.double)
    silence = torch.zeros_like(noise)
    rates = torch.tensor([44100, 48000])
    for value in (noise, silence):
        x = value.clone().requires_grad_()
        risks = hf_output_risks(x, value, rates)
        for risk in risks:
            grad = torch.autograd.grad(risk.sum(), x, retain_graph=True)[0]
            assert risk.count_nonzero() == grad.count_nonzero() == 0
    for prediction, target in ((silence, noise), (noise, silence)):
        x = prediction.clone().requires_grad_()
        risks = hf_output_risks(x, target, rates)
        for risk in risks:
            grad = torch.autograd.grad(risk.sum(), x, retain_graph=True)[0]
            assert torch.all(risk > 0) and grad.isfinite().all()
