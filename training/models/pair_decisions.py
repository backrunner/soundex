"""Equal-budget signed activity and ranking models for matched HF reversals."""

import numpy as np

# Indices into bin_action.predictors. Pair means are invariant to member order.
# Frequency, cutoff, relative bin level, contrast, level, HF/total, motion, proposal dB.
ACTIVITY = (0, 1, 3, 4, 5, 6, 9, 12)
# Frequency, relative bin level, L/R contrasts, own/L/R motion, correction, phase sine.
RANKING = (0, 3, 7, 8, 9, 10, 11, 13, 16)


def coordinates(features, common):
    x = (features - common["center"]) / common["scale"]
    return x.mean(axis=1)[:, ACTIVITY], (x[:, 1] - x[:, 0])[:, RANKING] / 2


def ridge(design, target, weight, bias=False):
    weight = weight / weight.sum()
    if bias:
        design = np.column_stack((design, np.ones(len(design))))
    penalty = np.full(design.shape[1], 0.01)
    if bias:
        penalty[-1] = 0
    h = design.T @ (weight[:, None] * design) + np.diag(penalty)
    rhs = design.T @ (weight * target)
    coef = np.linalg.solve(h, rhs)
    np.testing.assert_allclose(h @ coef, rhs, atol=1e-10)
    return coef.tolist()


def fit_split(x, y, weight, common, rank_choice):
    mean, difference = coordinates(x, common)
    target = y / common["target_scale"]
    ranking = ridge(difference, (target[:, 1] - target[:, 0]) / 2, weight)
    targets = dict(
        midpoint=target.mean(1), best=target.max(1), chosen=target[np.arange(len(y)), rank_choice]
    )
    return {
        arm: dict(rank=ranking, gate=ridge(mean, utility, weight, bias=True))
        for arm, utility in targets.items()
    }


def predict(x, common, head, arm):
    if arm == "shared":
        z = (x - common["center"]) / common["scale"]
        v = z @ common["coef"][:-1] + common["coef"][-1]
        return v.max(1), v.argmax(1)
    avg, diff = coordinates(x, common)
    margin = diff @ head["rank"]
    gate = avg @ head["gate"][:-1] + head["gate"][-1]
    if arm == "midpoint":
        gate += abs(margin)
    return gate, (margin > 0).astype(int)
