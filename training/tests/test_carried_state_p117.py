"""P117 carried-state training: matched schedules and the carried-state contract.
SPDX-License-Identifier: Apache-2.0
"""

import numpy as np
import torch

from models.envelope_predictor import BANDS, EnvelopePredictor
from scripts import run_envelope_carried_p117 as p117


def _data(frames, seed=0):
    rng = np.random.default_rng(seed)
    level = rng.uniform(-9, -4, (frames, BANDS)).astype(np.float16)
    return {
        "xd": rng.normal(-3, 1, (frames, 129)).astype(np.float16),
        "rd": np.stack([rng.uniform(-6, -3, frames), np.ones(frames)], -1).astype(np.float32),
        "xc": rng.normal(-2, 1, (frames, 129)).astype(np.float16),
        "rc": np.stack([rng.uniform(-6, -3, frames), np.ones(frames)], -1).astype(np.float32),
        "level": level,
        "deficit": (level - 0.1).astype(np.float16),
    }


def _sequences(lengths):
    out, start = [], 0
    for n in lengths:
        out.append({"start": start, "frames": n, "rate": 48000})
        start += n
    return out, start


def test_window_count_and_overlap():
    assert p117.windows_in(255) == 0
    assert p117.windows_in(256) == 1
    assert p117.windows_in(256 + 224) == 2
    assert p117.CONFIG["window"] - p117.CONFIG["advance"] == p117.CONFIG["warmup_frames"]


def test_schedules_are_arm_independent_and_supervision_matches():
    seqs, total = _sequences([256 + 224 * 3, 256 + 224 * 5, 256 + 224 * 2])
    data = _data(total)
    traces = {}
    for arm in p117.CONFIG["arms"]:
        torch.manual_seed(0)
        model = EnvelopePredictor("band", 8, 2)
        streams = p117.Streams(seqs, np.ones(len(seqs)), 4, np.random.default_rng(7))
        state, trace = None, []
        with torch.no_grad():
            for _ in range(6):
                rows, fresh, clean, gain = streams.batch()
                x, _t, _a, _r = p117._assemble(data, rows, clean, gain)
                y, state = p117.forward(model, x, state, arm, fresh)
                trace.append((rows, fresh.copy(), y))
                streams.advance()
        traces[arm] = trace
    for (rc, fc, yc), (rr, fr, yr) in zip(traces["carried"], traces["restart"], strict=True):
        assert np.array_equal(rc, rr) and np.array_equal(fc, fr)
        # Fresh slots start from zero in both arms: identical outputs.
        assert torch.equal(yc[fc], yr[fr])
    # Consecutive windows of one sequence overlap by exactly the warmup frames.
    rows0, rows1 = traces["carried"][0][0], traces["carried"][1][0]
    fresh1 = traces["carried"][1][1]
    for j in np.nonzero(~fresh1)[0]:
        assert rows1[j, 0] == rows0[j, p117.CONFIG["advance"]]


def test_carried_state_equals_one_continuous_stream():
    """Carried windows reproduce an unbroken GRU run over the same frames."""
    seqs, total = _sequences([256 + 224 * 4])
    data = _data(total, 1)
    torch.manual_seed(1)
    model = EnvelopePredictor("band", 8, 2).eval()
    streams = p117.Streams(seqs, np.ones(1), 1, np.random.default_rng(3))
    streams.slot[0].update({"k": 0, "fresh": True})
    state, outs = None, []
    with torch.no_grad():
        for _ in range(5):
            rows, fresh, clean, gain = streams.batch()
            x, *_ = p117._assemble(data, rows, clean, gain)
            y, state = p117.forward(model, x, state, "carried", fresh)
            outs.append((rows[0], y[0]))
            streams.advance()
        rows = np.arange(total)[None]
        x, *_ = p117._assemble(data, rows, clean, gain)  # The slot's own flag and gain.
        full, _ = model(x)
    for r, y in outs:
        assert torch.allclose(y, full[0, r], atol=1e-5)
