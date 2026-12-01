import numpy as np
import torch

from evaluation.restoration_panel import panel
from models.bin_action import BinActionHead
from models.rendered_veto import RenderedVeto, fit_ridge
from scripts.prepare_rendered_veto import REFERENCE, WINDOW, hf_power, sample_bins
from scripts.review_rendered_veto import ARMS, CLEAN, OPTIONS, PRIMARY, choose


def test_native_label_matches_independent_pcm_rulers_at_both_rates():
    rng = np.random.default_rng(103)
    for rate in (44100, 48000):
        ref = rng.normal(0, 0.03, (32768, 1)).astype("f")
        align = np.roll(ref, 128, axis=0)
        assert hf_power(align, ref, rate) == (0, 0)
        changed = align.copy()
        changed[16000:16256] += rng.normal(0, 0.001, (256, 1))
        x, y = changed[WINDOW].astype("d"), ref[REFERENCE].astype("d")
        per = panel(x, y, rate)["resolutions"]
        p, m = hf_power(changed, ref, rate)
        np.testing.assert_allclose(
            p, np.mean([v["hf_magnitude_error_rms"] ** 2 for v in per.values()]), rtol=1e-12
        )
        np.testing.assert_allclose(m, np.mean((x - y) ** 2))
        # Weak signal scales quadratically. Silence and a correct reference are fixed points.
        np.testing.assert_allclose(
            hf_power(changed / 1024, ref / 1024, rate), np.array([p, m]) / 1024**2
        )
        assert hf_power(ref * 0, ref * 0, rate) == (0, 0)


def test_sampling_and_ridge_match_registration():
    r = np.random.default_rng(9)
    for count in (0, 1, 7, 12, 129):
        d = np.arange(count + 1)
        p = sample_bins(d, r)
        idx = [i for i, _ in p]
        assert len(set(idx)) == len(idx) and all(d[i] > 0 for i in idx)
        np.testing.assert_allclose(sum(v for _, v in p), count)
    x = r.normal(size=(180, 17))
    y = x[:, 1] + 0.25 * x[:, 3]
    w = r.uniform(0.1, 1, len(x))
    model, z = fit_ridge(x, y, w)
    np.testing.assert_allclose(w @ (y - z * model["target_scale"]), 0, atol=1e-12)
    coef = np.array(model["coef"])
    A = np.column_stack(((x - model["center"]) / model["scale"], np.ones(len(x))))

    def loss(v):
        return np.average((A @ v - y / model["target_scale"]) ** 2, weights=w) + 0.01 * (
            v[:-1] @ v[:-1]
        )

    e = r.normal(size=len(coef)) * 1e-5
    np.testing.assert_allclose((loss(coef + e) - loss(coef - e)) / 2e-5, 0, atol=1e-9)


def test_veto_only_suppresses_original_reversals():
    torch.manual_seed(27)
    parent = BinActionHead("three").eval()
    x = torch.rand(2, 2, 1, 129) * 10 - 50
    p = x.clone()
    p[:, 0] += 3
    cond = torch.tensor([[[1.0, 0.85, 1.0]], [[1.0, 0.80, 1.0]]])
    mem = torch.rand(2, 130)
    mem[:, -1] = 1
    with torch.no_grad():
        for v in parent.parameters():
            v.zero_()
        parent.regressor[-1].bias.fill_(-2)
        base = parent.select(x, cond, p, mem)
        assert (base == 2).any()
        params = dict(center=[0] * 17, scale=[1] * 17, coef=[0] * 17 + [1])
        go = RenderedVeto(parent, params, 0).eval()
        stop = RenderedVeto(parent, params, None).eval()
        assert torch.equal(go.select(x, cond, p, mem), base)
        assert torch.equal(stop.select(x, cond, p, mem), torch.where(base == 2, 1, base))
        out, _ = stop(x, cond, p, mem)
        assert torch.equal(out[:, 1], p[:, 1])
        assert torch.equal(out[:, 0][base == 2], x[:, 0][base == 2])


def test_calibration_keeps_clean_constraints_and_breaks_ties_toward_off():
    rows = []
    for arm in ARMS:
        for i, option in enumerate(OPTIONS):
            for role in ("clean", "paired"):
                vals = (
                    ([1, 0, 0] if role == "clean" else [0, 1, 2])
                    if arm == "rendered"
                    else [2, 2, 2]
                )
                for src in ("a", "b"):
                    rows.append(
                        dict(
                            path=arm + "/" + option,
                            source=src,
                            role=role,
                            scores={k: vals[i] for k in set(CLEAN + PRIMARY)},
                        )
                    )
    assert choose(rows, "rendered")["selected"] == "upper"
    assert choose(rows, "direct")["selected"] == "off"
