"""HF frame power and exact adjacent-hop products in 256/128 Hann synthesis."""

import numpy as np

from evaluation.restoration_evidence import spectral_dynamics
from evaluation.restoration_panel import _band
from models.fused_spectrum import BURN

HOP = 128
WINDOW = np.hanning(2 * HOP + 1)[:-1]
DENOM = WINDOW[:HOP] ** 2 + WINDOW[HOP:] ** 2


def reference_frames(clean):
    """Rust analyzes the previous and current input hop, starting from silence."""
    pcm = np.pad(clean.astype(np.float64).T, ((0, 0), (HOP, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(pcm, 2 * HOP, axis=-1)[:, ::HOP]
    return np.fft.rfft(frames * WINDOW)


def overlap_halves(spectra):
    """Previous tail and current head on the common fully warmed score support."""
    frames = np.fft.irfft(spectra, n=2 * HOP) * WINDOW
    return frames[:, BURN - 1 : -2, HOP:] / DENOM, frames[:, BURN:-1, :HOP] / DENOM


def powers(spectra):
    previous, current = overlap_halves(spectra)
    own = float(np.mean(previous**2 + current**2))
    cross = float(2 * np.mean(previous * current))
    total = float(np.mean((previous + current) ** 2))
    if not np.isclose(own + cross, total, rtol=1e-12, atol=1e-14 * own):
        raise ValueError("adjacent-frame power identity failed")
    return {"self_power": own, "cross_power": cross, "sum_power": total}


def polar(db, phase):
    return 10 ** (np.asarray(db, dtype=np.float64) / 20) * np.exp(1j * phase.astype(np.float64))


def trace_spectra(traces, channels):
    def features(key):
        return (
            np.asarray([h[key] for h in traces], dtype=np.float64)
            .reshape(-1, channels, 2, HOP + 1)
            .transpose(1, 0, 2, 3)
        )

    def dsp(key):
        return np.asarray([[c[key] for c in h["dsp"]] for h in traces]).swapaxes(0, 1)

    pred, observed = features("prediction"), features("features")
    pred[:, :, 0] = pred[:, :, 0].clip(-200, 100)
    activity = np.where(dsp("active")[:, :, None, None], pred, observed)
    fused_db = dsp("fused_db")
    return {
        "raw_ola": polar(pred[:, :, 0], pred[:, :, 1]),
        "activity_ola": polar(activity[:, :, 0], activity[:, :, 1]),
        "magnitude_ola": polar(fused_db, activity[:, :, 1]),
        "phase_ola": polar(fused_db, dsp("fused_phase")),
    }


def frame_scores(spectra, reference, rate, native_pcm):
    if spectra.shape != reference.shape or spectra.shape[-1] != HOP + 1:
        raise ValueError("matched physical-channel frame spectra required")
    previous, current = overlap_halves(spectra)
    wave = (previous + current).reshape(len(spectra), -1).T
    delta = wave - native_pcm
    check = {"maximum": float(np.abs(delta).max()), "rms": float(np.mean(delta**2) ** 0.5)}
    if not (check["maximum"] <= 2**-14 and check["rms"] <= 2e-5):
        raise ValueError(f"Rust stage reconstruction mismatch: {check}")
    hz = np.fft.rfftfreq(2 * HOP, 1 / rate)
    high = hz >= 8000
    sides = np.full(len(hz), 2.0)
    sides[[0, -1]] = 1
    scale = np.sqrt(sides / (2 * HOP * (WINDOW @ WINDOW)))
    a, b = ((s[:, BURN:-1, high] * scale[high]) for s in (spectra, reference))
    metrics = {**_band(a, b), **spectral_dynamics(a, b)}
    metrics["prediction_power"] = float(np.square(abs(a)).sum(-1).mean())
    metrics["reference_power"] = float(np.square(abs(b)).sum(-1).mean())
    vals, ref = (powers(s * high) for s in (spectra, reference))
    for name in vals:
        metrics[name] = vals[name]
        metrics["reference_" + name] = ref[name]
        metrics["abs_" + name + "_error"] = abs(vals[name] - ref[name])
    return metrics, check
