import numpy as np
import pytest
import torch

from models.editable_change import ARMS, calibrated_magnitude, change_risk, fusion_inputs
from models.fused_spectrum import BURN


@pytest.mark.parametrize("amplitude", [1e-8, 0.09])
@pytest.mark.parametrize("arm", ARMS)
def test_signed_changes_derivatives_and_original_reference(arm, amplitude):
    generator = torch.Generator().manual_seed(93)
    rates = torch.tensor([44100, 48000])
    a, t, d = [
        torch.rand(2, 17, 129, generator=generator, dtype=torch.float64) * amplitude
        for _ in range(3)
    ]
    a.requires_grad_()
    t.requires_grad_()
    w = torch.rand(a.shape, generator=generator, dtype=a.dtype).requires_grad_()
    z = change_risk(a, t, w, rates, arm)
    g, gt, gw = torch.autograd.grad(z.sum(), (a, t, w), allow_unused=True)
    assert gt is None and gw is None and g.norm() > 0
    eps = 1e-5
    za, zb = [change_risk(a + sign * eps * d, t, w, rates, arm) for sign in (1, -1)]
    torch.testing.assert_close((g * d).sum(), (za - zb).sum() / (2 * eps), rtol=1e-5, atol=1e-14)
    for truth in (a.detach(), torch.zeros_like(a)):
        match = truth.clone().requires_grad_()
        exact = change_risk(match, truth, w, rates, arm)
        assert (
            exact.count_nonzero() == 0
            and torch.autograd.grad(exact.sum(), match)[0].count_nonzero() == 0
        )
    assert (
        change_risk(a[:, :1].expand_as(a), t[:, :1].expand_as(t), w, rates, arm).count_nonzero()
        == 0
    )
    if arm.startswith("editable"):
        assert change_risk(a, t, w * 0, rates, arm).count_nonzero() == 0
        torch.testing.assert_close(
            change_risk(a, t, torch.ones_like(w), rates, arm),
            change_risk(a, t, w, rates, arm.replace("editable", "whole")),
        )


def test_constant_energy_redistribution_and_rate_specific_support():
    a = torch.zeros(2, 8, 129, dtype=torch.double)
    t = a.clone()
    a[:, :, 76] = 1
    t[:, ::2, 76] = 1
    t[:, 1::2, 81] = 1
    w = torch.ones_like(a)
    rate = torch.tensor([44100, 48000])
    assert change_risk(a, t, w, rate, "editable_scalar").count_nonzero() == 0
    torch.testing.assert_close(
        change_risk(a, t, w, rate, "editable_bins"), torch.full((2,), np.sqrt(2), dtype=a.dtype)
    )
    t = a.clone()
    t[:, ::2, 44] = 1
    values = change_risk(a, t, w, rate, "whole_bins")
    assert values.tolist() == [0, 1]


def test_native_db_fusion_endpoints_and_one_sided_hann_calibration():
    pred = torch.full((1, 2, BURN + 4, 129), -20.0)
    obs = torch.full_like(pred, -40.0)
    truth = pred[:, 0, BURN:-1]
    weights = torch.tensor([0.0, 0.5, 1.0]).reshape(1, 3, 1).expand_as(truth)
    mag, ref = fusion_inputs(pred, obs, truth, weights)
    scale = np.ones(129) * 2
    scale[[0, -1]] = 1
    scale = np.sqrt(scale / (256 * np.square(np.hanning(257)[:-1]).sum()))
    np.testing.assert_allclose(ref[0, 0].numpy(), scale * 0.1)
    np.testing.assert_allclose(mag[0].numpy(), np.array([0.01, 0.055, 0.1])[:, None] * scale)
    torch.testing.assert_close(ref, calibrated_magnitude(truth))


def test_sealed_features_check_content_and_both_pcm_roles(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from evaluation import editable_support as native
    from scripts.run_longform_review import receipt

    seed = "851"
    dest = tmp_path / "features" / seed / "000.npz"
    dest.parent.mkdir(parents=True)
    pcm = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    obj = SimpleNamespace(
        batch={
            "identity": torch.tensor([False, True]),
            "rate": torch.tensor([44100, 44100]),
            "pcm": pcm,
        }
    )
    x = torch.zeros(1, 2, 4, 129)
    monkeypatch.setattr(native, "paired_features", lambda *args: [x])
    truth = np.ones((1, 2, 129), np.float32)
    np.savez(
        dest,
        weights=truth,
        truth=truth,
        clean=[native.fingerprint(pcm[1])],
        dry=[native.fingerprint(pcm[0])],
        rates=[44100],
    )
    receipt([dest], tmp_path / f"features-{seed}.json")
    args = (tmp_path, tmp_path, {}, seed, 0, [(obj, None)])
    assert torch.equal(native.feature_batches(*args)[0][1], torch.from_numpy(truth))
    pcm[1, 0] += 1
    with pytest.raises(ValueError, match="PCM drift"):
        native.feature_batches(*args)
    with dest.open("ab") as f:
        f.write(b"extra data after zip footer")
    with pytest.raises(ValueError, match="sealed batch"):
        native.feature_batches(*args)
