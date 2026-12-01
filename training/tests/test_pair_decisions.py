import numpy as np

from models.pair_decisions import coordinates, fit_split, predict
from models.rendered_veto import fit_ridge
from scripts.study_pair_decisions import actions


def test_separate_targets_have_matched_capacity_and_are_equivariant():
    rng = np.random.default_rng(105)
    x = rng.normal(size=(200, 2, 17))
    y = rng.normal(size=(200, 2))
    w = rng.uniform(0.2, 2, size=len(x))
    common, _ = fit_ridge(x.reshape(-1, 17), y.ravel(), np.repeat(w / 2, 2))
    target = rng.integers(2, size=len(y))
    m = fit_split(x, y, w, common, target)
    flipped = fit_split(x[:, ::-1], y[:, ::-1], w, common, 1 - target)
    avg, diff = coordinates(x, common)
    for arm, head in m.items():
        assert len(head["gate"]) + len(head["rank"]) == len(common["coef"]) == 18
        np.testing.assert_allclose(head["rank"], m["best"]["rank"])
        np.testing.assert_allclose(head["rank"], flipped[arm]["rank"], atol=1e-12)
        np.testing.assert_allclose(head["gate"], flipped[arm]["gate"], atol=1e-12)
        g, side = predict(x, common, head, arm)
        f, s = predict(x[:, ::-1], common, head, arm)
        np.testing.assert_allclose(f, g)
        np.testing.assert_array_equal(s, 1 - side)
        truth = {"chosen": y[np.arange(len(y)), target], "best": y.max(1), "midpoint": y.mean(1)}[
            arm
        ] / common["target_scale"]
        coef = np.array(head["gate"])

        def loss(v, truth=truth):
            return np.average((avg @ v[:-1] + v[-1] - truth) ** 2, weights=w) + 0.01 * (
                v[:-1] @ v[:-1]
            )

        step = rng.normal(0, 1e-5, len(coef))
        np.testing.assert_allclose(loss(coef + step), loss(coef - step), atol=1e-12, rtol=0)
        reference = (y[:, 1] - y[:, 0]) / (2 * common["target_scale"])
        slope = np.array(head["rank"])
        grad = diff.T @ ((w / w.sum()) * (diff @ slope - reference)) + 0.01 * slope
        np.testing.assert_allclose(grad, 0, atol=1e-12)
    assert np.average(predict(x, common, m["best"], "best")[0], weights=w) > np.average(
        predict(x, common, m["chosen"], "chosen")[0], weights=w
    )


def test_negative_targets_silence_weak_and_tied_members():
    x = np.zeros((10, 2, 17))
    w = np.ones(10)
    for sign in [0, -1e-16, 1e-16]:
        y = np.full((10, 2), sign)
        common, _ = fit_ridge(x.reshape(-1, 17), y.ravel(), np.repeat(w, 2))
        m = fit_split(x, y, w, common, np.zeros(10, int))
        for arm, head in m.items():
            act, side = predict(x, common, head, arm)
            np.testing.assert_array_equal(side, 0)
            np.testing.assert_array_equal(actions(act, side, "zero", 1), int(sign > 0))
            np.testing.assert_array_equal(actions(act, side, "off", 1), 0)
            np.testing.assert_array_equal(actions(act, side, "upper", act[0]), 0)
