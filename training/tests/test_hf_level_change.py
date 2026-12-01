import pytest
import torch

from models.hf_level_change import hf_change_risks


@pytest.mark.parametrize("rate", [44100, 48000])
def test_reference_silence_and_signed_gain_modulation(rate):
    n = torch.arange(8192, dtype=torch.float64)
    carrier = torch.sin(2 * torch.pi * 72 * n / 256)
    env = 0.1 + 0.08 * torch.cos(2 * torch.pi * n / 4096)
    ref = (carrier * env)[None].requires_grad_()
    rates = torch.tensor([rate])
    copy = ref.detach().clone().requires_grad_()
    for term in hf_change_risks(copy, ref, rates):
        assert term.item() == 0
        assert torch.autograd.grad(term, copy, retain_graph=True)[0].count_nonzero() == 0
    assert ref.grad is None
    reverse = (carrier * (0.2 - env))[None]
    shifted = (torch.sin(2 * torch.pi * 92 * n / 256) * env)[None]
    level, bins = hf_change_risks(shifted, ref, rates)
    assert level < 1e-6 and bins > 0.01
    assert hf_change_risks(reverse, ref, rates)[0] > 0.1
    zero = torch.zeros_like(copy).requires_grad_()
    terms = hf_change_risks(zero, ref, rates)
    assert all(z > 0 for z in terms)
    assert torch.autograd.grad(sum(terms), zero)[0].count_nonzero() == 0
    assert all(z.item() == 0 for z in hf_change_risks(zero, zero.detach(), rates))
    loss = sum(hf_change_risks(copy, zero, rates))
    assert loss > 0 and torch.isfinite(torch.autograd.grad(loss, copy)[0]).all()


@pytest.mark.parametrize("amplitude", [1e-8, 0.12])
def test_mixed_rates_and_directional_derivatives(amplitude):
    gen = torch.Generator().manual_seed(90)
    x, y, direction = (
        torch.randn(2, 6144, dtype=torch.float64, generator=gen) * amplitude for _ in range(3)
    )
    rates = torch.tensor([44100, 48000])
    x.requires_grad_()
    eps = 1e-5
    a, b = (
        hf_change_risks(x + eps * direction, y, rates),
        hf_change_risks(x - eps * direction, y, rates),
    )
    for i, z in enumerate(hf_change_risks(x, y, rates)):
        g = torch.autograd.grad(z.sum(), x, retain_graph=True)[0]
        assert z.min() > 0 and g.norm() > 0 and torch.isfinite(g).all()
        torch.testing.assert_close(
            (g * direction).sum(), (a[i] - b[i]).sum() / (2 * eps), rtol=1e-5, atol=1e-14
        )
        torch.testing.assert_close(
            z.flip([0]), hf_change_risks(x.flip([0]), y.flip([0]), rates.flip([0]))[i]
        )
    with pytest.raises(ValueError):
        hf_change_risks(x[:, :2559], y[:, :2559], rates)


@pytest.mark.parametrize("rate,channels", [(44100, 1), (48000, 2)])
def test_independent_native_decomposition(rate, channels):
    import numpy as np

    from evaluation.hf_level_change import change_components
    from evaluation.restoration_evidence import extended_panel

    rng = np.random.default_rng(90)
    ref = rng.normal(0, 0.1, (24576, channels))
    wave = ref * np.linspace(0.5, 1.25, len(ref))[:, None]
    assert all(v == 0 for v in change_components(ref, ref, rate)[0].values())
    vals, per = change_components(wave, ref, rate)
    assert (
        min(
            vals[k]
            for k in (
                "level_rise_rms",
                "level_fall_rms",
                "level_change_power",
                "shape_change_power",
            )
        )
        > 0
    )
    independent = extended_panel(wave, ref, rate)
    for size, row in per.items():
        np.testing.assert_allclose(
            row["total_change_power"] ** 0.5,
            independent["resolutions"][size]["hf_spectral_dynamics_error_rms"],
            rtol=1e-10,
        )
    np.testing.assert_allclose(
        vals["level_rise_rms"],
        change_components(wave[::-1], ref[::-1], rate)[0]["level_fall_rms"],
        rtol=0.03,
    )
