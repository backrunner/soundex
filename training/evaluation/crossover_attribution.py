"""Offline analysis of the two magnitude contributions on native trace timelines."""

import numpy as np
import torch

from models.complex_synthesis import synthesize

STAGES = ("activity_ola", "magnitude_ola")


def trace_features(report, key):
    """Mono trace layout is hop, feature plane, physical frequency bin."""
    return np.asarray([hop[key] for hop in report["traces"]], np.float32).reshape(-1, 2, 129)


def split_trace(report):
    """Return complex retained/model terms in the exact native magnitude frame.

    The magnitude stage uses activity phase for both terms. Assign the tiny
    dB round-trip remainder in the Rust fused magnitude to the model term.
    Return its size against the nominal weighted model magnitude separately.
    """
    trace = report["traces"]
    obs = trace_features(report, "features").astype(float)
    pred = trace_features(report, "prediction").astype(float)
    active = np.asarray([h["dsp"][0]["active"] for h in trace])
    weights = np.asarray([h["dsp"][0]["magnitude_weights"] for h in trace], np.float32)
    fused = np.asarray([h["dsp"][0]["fused_db"] for h in trace], np.float32).astype(float)
    if (
        weights.shape != fused.shape
        or weights.shape != obs[:, 0].shape
        or not np.all((weights >= 0) & (weights <= 1))
        or np.any(weights[~active] != 0)
    ):
        raise ValueError("unexpected detector or support in magnitude trace")
    observed = 10 ** (obs[:, 0] / 20)
    predicted = 10 ** (np.clip(pred[:, 0], -200, 100) / 20)
    activity = np.where(active[:, None], predicted, observed)
    carrier = np.exp(1j * np.where(active[:, None], pred[:, 1], obs[:, 1]))
    final = 10 ** (fused / 20)
    retained = (1 - weights.astype(float)) * observed
    generated = weights.astype(float) * activity
    remainder = final - (retained + generated)
    pairs = {
        STAGES[0]: ((1 - weights.astype(float)) * activity * carrier, generated * carrier),
        STAGES[1]: (retained * carrier, (generated + remainder) * carrier),
    }
    if not all(np.isfinite(z).all() for pair in pairs.values() for z in pair):
        raise ValueError("nonfinite crossover reconstruction")
    return pairs, remainder * carrier, weights, active


def ola(spectra):
    """Linear FP64 OLA using the project synthesis window and frame support."""
    return synthesize(torch.from_numpy(np.stack(spectra))).numpy().T


def component_arms(base, candidate, retained, generated):
    """Hold exact actual endpoints and split their finite change in PCM.

    The remainders are measured from finite Rust arithmetic. Anchor both
    endpoints exactly. Reallocate the remainder to either branch for a
    numerical sensitivity analysis of the two synthetic hybrid signals.
    """
    residual = (candidate - base) - (retained + generated)
    center = 0.5 * residual
    return {
        "00": base,
        "10": base + retained + center,
        "01": base + generated + center,
        "11": candidate,
    }, residual


def interference_power(retained, generated, rate):
    """Signed post-OLA cross power and its HF component, averaged over channels."""
    n = len(retained)
    high = np.fft.rfftfreq(n, 1 / rate) >= 8000
    side = np.full(n // 2 + 1, 2.0)
    side[0] = 1
    if n % 2 == 0:
        side[-1] = 1
    r, g = (np.fft.rfft(a, axis=0) / n for a in (retained, generated))

    def power(x):
        return float(np.mean(np.sum(np.abs(x) ** 2 * side[high, None], axis=0)))

    rp, gp, whole = map(power, (r[high], g[high], (r + g)[high]))
    cross = float(np.mean(np.sum(2 * np.real(r[high] * g[high].conj()) * side[high, None], axis=0)))
    if not np.isclose(whole, rp + gp + cross, rtol=1e-10, atol=1e-24):
        raise ValueError("HF coherent cross-power accounting failed")
    return dict(
        retained_hf_power=rp, generated_hf_power=gp, cross_hf_power=cross, summed_hf_power=whole
    )
