import numpy as np

from scripts.audit_pair_choices import choices, fit_heads, matched_pairs, sample_pairs


def test_pair_sampling_preserves_hop_channel_band_and_power():
    rng = np.random.default_rng(104)
    for rate in (44100, 48000):
        power = rng.uniform(1, 1.045, (4, 2, 129))
        hz = np.arange(129) * rate / 256
        power[..., hz < 8000] = 0
        power[0] = 0
        pairs = matched_pairs(power, rate)
        h, c, a, b = pairs.T
        assert (h > 0).all()
        assert len(set(zip(h, c, a, strict=True)) | set(zip(h, c, b, strict=True))) == len(h) * 2
        bands = np.searchsorted([12000, 16000], hz, side="right")
        np.testing.assert_array_equal(bands[a], bands[b])
        assert (
            (power[h, c, a] <= power[h, c, b]) & (power[h, c, b] <= 1.05 * power[h, c, a])
        ).all()
        for population in (pairs, pairs[:3], pairs[:0]):
            draws, inverse = sample_pairs(population, power, 104)
            assert len(draws) == min(len(population), 8)
            np.testing.assert_allclose(inverse.sum(), len(population))
            assert {tuple(v) for v in draws} <= {tuple(v) for v in population}


def test_pair_loss_uses_same_cross_fold_scales_and_responds_to_signed_margin():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(40, 2, 17))
    y = 0.2 * x[..., 1] + 0.1 * x[..., 2] ** 2
    w = rng.uniform(0.2, 2, len(x))
    heads = fit_heads(x, y, w)
    swapped = fit_heads(x[:, ::-1], y[:, ::-1], w)
    for arm in heads:
        np.testing.assert_allclose(heads[arm]["coef"], swapped[arm]["coef"], atol=1e-12)
    base, pair = heads["scalar"], heads["pair"]
    for k in ("center", "scale", "target_scale"):
        np.testing.assert_array_equal(base[k], pair[k])
    x = np.concatenate(((x - base["center"]) / base["scale"], np.ones((*y.shape, 1))), axis=-1)
    y /= base["target_scale"]

    def objective(coef):
        e = x @ coef - y
        return np.average(
            (e**2).mean(1) + 0.5 * (e[:, 1] - e[:, 0]) ** 2, weights=w
        ) + 0.01 * np.sum(coef[:-1] ** 2)

    coef = np.array(pair["coef"])
    assert objective(coef) < objective(np.array(base["coef"]))
    step = rng.normal(0, 1e-5, len(coef))
    np.testing.assert_allclose(objective(coef + step), objective(coef - step), atol=1e-12, rtol=0)
    for scale in (0, 1e-8):
        tiny = fit_heads(x[..., :17], y * scale, w)
        assert np.isfinite(tiny["pair"]["coef"]).all()
        if scale == 0:
            np.testing.assert_array_equal(tiny["pair"]["coef"], np.zeros(18))


def test_optional_action_and_empty_pair_ties():
    s = np.array([[0, 0], [-1, -2], [2, 2], [-2, 1], [2, -3]])
    np.testing.assert_array_equal(choices(s, True), [0, 0, 1, 2, 1])
    np.testing.assert_array_equal(choices(s, False), [1, 1, 1, 2, 1])
    assert choices(s[:0], True).shape == (0,)
