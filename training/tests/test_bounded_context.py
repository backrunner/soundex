"""P116 bounded GRU context: weights, causality and two-instance equivalence.
SPDX-License-Identifier: Apache-2.0
"""

import numpy as np
import torch

from evaluation import envelope_fill as ef
from models.envelope_predictor import EnvelopePredictor, features

PERIOD, WARMUP = 256, 32


def _power(frames, seed=0):
    rng = np.random.default_rng(seed)
    return rng.gamma(1.0, 1e-6, (frames, 129)) * np.linspace(1, 1e-3, 129)


def _model(seed=0):
    torch.manual_seed(seed)
    return EnvelopePredictor("band", 16, 2).eval()


def test_weights_cover_only_supervised_ages_and_sum_to_one():
    age = np.arange(PERIOD)
    w = ef.context_weight(age, PERIOD, WARMUP)
    assert np.all(w[:WARMUP] == 0)
    assert w[PERIOD // 2] == 1 and w[PERIOD // 2 + WARMUP - 1] == 1
    assert np.all((w >= 0) & (w <= 1))
    a0, a1 = ef.context_ages(5 * PERIOD, PERIOD)
    late = np.arange(5 * PERIOD) >= PERIOD // 2
    total = ef.context_weight(a0, PERIOD, WARMUP) + ef.context_weight(a1, PERIOD, WARMUP)
    assert np.allclose(total[late], 1.0)
    assert a0.max() < PERIOD and a1.max() < PERIOD


def test_matches_explicit_two_instance_stepping():
    model, power = _model(), _power(3 * PERIOD + 77)
    got = ef.predict_bounded(model, power, 48000, PERIOD, WARMUP)
    x, ref = features(power, 48000)
    xt = torch.as_tensor(x, dtype=torch.float32)
    a0, a1 = ef.context_ages(len(x), PERIOD)
    states, outs = [None, None], [[], []]
    with torch.no_grad():
        for t in range(len(x)):
            for k, age in enumerate((a0[t], a1[t])):
                if age == 0:
                    states[k] = None
                y, states[k] = model(xt[t][None, None], states[k])
                outs[k].append(y[0, 0].double().numpy())
    y0, y1 = np.array(outs[0]), np.array(outs[1])
    w0, w1 = ef.context_weight(a0, PERIOD, WARMUP), ef.context_weight(a1, PERIOD, WARMUP)
    early = np.arange(len(x)) < PERIOD // 2
    w0, w1 = np.where(early, 1.0, w0), np.where(early, 0.0, w1)
    want = w0[:, None] * y0 + w1[:, None] * y1 + ref[:, None]
    assert np.max(np.abs(got - want)) < 1e-5


def test_is_causal_and_bounded():
    model, power = _model(1), _power(4 * PERIOD, 1)
    base = ef.predict_bounded(model, power, 44100, PERIOD, WARMUP)
    changed = power.copy()
    changed[2 * PERIOD :] *= 100.0
    after = ef.predict_bounded(model, changed, 44100, PERIOD, WARMUP)
    assert np.array_equal(base[: 2 * PERIOD], after[: 2 * PERIOD])
    # A perturbation is forgotten once both instances have restarted after it.
    early = power.copy()
    early[:10] *= 100.0
    forgotten = ef.predict_bounded(model, early, 44100, PERIOD, WARMUP)
    assert np.allclose(base[PERIOD + PERIOD // 2 :], forgotten[PERIOD + PERIOD // 2 :])
