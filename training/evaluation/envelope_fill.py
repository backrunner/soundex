"""P108 offline proxy of a deployable envelope-driven copy-up fill.

Per physical channel and causal frame: the Rust bandwidth detector (ported
exactly: peak-60 dB top-down scan, alpha 0.1, 0.85 Nyquist, 10-frame hangover,
silence reset) gives a cutoff; above it, a hop-coherent copy-up of the 4 kHz
to cutoff band is added with energy max(predicted - present, 0) per band (or
bin). Input is never attenuated. Synthesis is Rust-matching Hann WOLA. This is
a Python proxy; native Rust correspondence is a separate, required check.
SPDX-License-Identifier: Apache-2.0
"""

import itertools

import numpy as np
import torch

from models.envelope_predictor import (
    BANDS,
    CALIBRATION,
    FFT_SIZE,
    HOP,
    LOW_HZ,
    band_index,
    band_matrix,
    bin_hz,
    features,
    high_bins,
    stft_power,
)

THRESHOLD_DB = -60.0
ALPHA = 0.1
MIN_RATIO = 0.85
HANGOVER = 10
MAX_GAIN = 1e3


def detector(spec, frames_pcm, rate):
    """Per-frame (smoothed bandwidth Hz, needs_enhancement), as soundex-dsp."""
    log_mag = 20 * np.log10(np.maximum(np.abs(spec), 1e-10))
    resolution = (rate / 2) / (log_mag.shape[1] - 1)
    smoothed, hang = 0.0, 0
    bw, needs = np.zeros(len(spec)), np.zeros(len(spec), bool)
    for t, row in enumerate(log_mag):
        above = np.nonzero(row[1:] > row.max() + THRESHOLD_DB)[0]
        detected = (above[-1] + 1) * resolution if len(above) else 0.0
        smoothed = detected if smoothed == 0.0 else ALPHA * detected + (1 - ALPHA) * smoothed
        bw[t] = smoothed
        if np.all(np.abs(frames_pcm[t]) <= 1e-10):
            smoothed, hang = 0.0, 0
            continue
        need = smoothed / (rate / 2) < MIN_RATIO
        if need:
            hang = HANGOVER
        elif hang > 0:
            hang -= 1
            need = True
        needs[t] = need
    return bw, needs


def wola(spec, length):
    """Inverse of `stft_power` framing with Hann synthesis / sum(w^2)."""
    w = np.hanning(FFT_SIZE + 1)[:-1]
    frames = np.fft.irfft(spec, FFT_SIZE, axis=-1) * w
    out = np.zeros(len(spec) * HOP + FFT_SIZE)
    weight = np.zeros_like(out)
    for t in range(len(spec)):
        out[t * HOP : t * HOP + FFT_SIZE] += frames[t]
        weight[t * HOP : t * HOP + FFT_SIZE] += w * w
    out = out / np.maximum(weight, 1e-12)
    pcm = out[FFT_SIZE - HOP :][:length]
    return np.pad(pcm, (0, length - len(pcm)))


def predict(model, power, rate):
    """Absolute log10 power per output unit for every frame (causal GRU)."""
    x, ref = features(power, rate)
    with torch.no_grad():
        y, _ = model(torch.as_tensor(x[None], dtype=torch.float32))
    return y[0].double().numpy() + ref[:, None]


def context_weight(age, period, warmup):
    """P116 bounded-context crossfade weight of a GRU state that is `age` frames old.

    Zero during warmup, a linear ramp to one at period/2, one for `warmup` frames,
    then a linear ramp to zero at `period`. Two instances staggered by period/2
    have weights summing to one, and only states aged [warmup, period) - the ages
    supervised by `period`-frame training segments - contribute.
    """
    half = period // 2
    ramp = half - warmup
    age = np.asarray(age, np.float64)
    up = np.clip((age - warmup) / ramp, 0.0, 1.0)
    down = np.clip(1.0 - (age - half - warmup) / ramp, 0.0, 1.0)
    return np.where(age < half, up, down)


def context_ages(frames, period):
    """Per-frame state age of the two bounded-context instances.

    Instance 0 restarts from a zero state at frames 0, P, 2P, ...; instance 1 at
    P/2, 3P/2, ... and before its first restart runs from frame 0 (equal to 0).
    """
    t = np.arange(frames)
    half = period // 2
    return t % period, np.where(t < half, t, (t - half) % period)


def _chunked(model, x, starts):
    """Run the GRU from a zero state over each [start, next start) chunk."""
    spans = list(itertools.pairwise([*starts, len(x)]))
    longest = max(b - a for a, b in spans)
    batch = np.zeros((len(spans), longest, x.shape[1]), np.float32)
    for i, (a, b) in enumerate(spans):
        batch[i, : b - a] = x[a:b]
    with torch.no_grad():
        y, _ = model(torch.as_tensor(batch))
    y = y.double().numpy()
    return np.concatenate([y[i, : b - a] for i, (a, b) in enumerate(spans)])


def predict_bounded(model, power, rate, period, warmup):
    """Absolute log10 power per unit with P116 bounded GRU context (see `context_weight`).

    Equivalent to stepping two causal instances frame by frame with the scheduled
    zero-state restarts and mixing their log10 outputs; no frame uses future input.
    """
    if period % 2 or not 0 <= warmup < period // 2:
        raise ValueError("bounded context needs an even period and warmup < period/2")
    x, ref = features(power, rate)
    n, half = len(x), period // 2
    y0 = _chunked(model, x, list(range(0, n, period)))
    y1 = _chunked(model, x, [0, *range(half, n, period)])
    a0, a1 = context_ages(n, period)
    w0, w1 = context_weight(a0, period, warmup), context_weight(a1, period, warmup)
    early = np.arange(n) < half  # Both instances are identical before the first stagger.
    w0, w1 = np.where(early, 1.0, w0), np.where(early, 0.0, w1)
    if not np.allclose(w0 + w1, 1.0):
        raise AssertionError("bounded-context weights must sum to one")
    return w0[:, None] * y0 + w1[:, None] * y1 + ref[:, None]


def fill_channel(
    pcm, rate, mode, model=None, reference=None, gate_db=None, context=None, return_spectrum=False
):
    """One physical channel. mode: 'band' | 'bin' | 'band_deficit' (model) or
    'oracle_band' (reference). Level modes fill max(predicted - present, 0);
    'band_deficit' predicts the missing band energy itself and adds it directly.
    `context=(period, warmup)` selects P116 bounded GRU context; None streams.
    `return_spectrum` returns the filled STFT (before WOLA) for joint-channel stages."""
    pcm = np.asarray(pcm, np.float64)
    power, spec = stft_power(pcm)
    padded = np.concatenate([np.zeros(FFT_SIZE - HOP), pcm, np.zeros(len(spec) * HOP - len(pcm))])
    frames_pcm = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::HOP][: len(spec)]
    bw, needs = detector(spec, frames_pcm, rate)
    if mode == "oracle_band":
        ref_power, _ = stft_power(reference)
        target = np.log10(ref_power @ band_matrix(rate) + 1e-30)
    elif mode in ("band", "bin", "band_deficit"):
        target = (
            predict(model, power, rate)
            if context is None
            else predict_bounded(model, power, rate, *context)
        )
    else:
        raise ValueError("unknown fill mode")
    hz = bin_hz(rate)
    resolution = (rate / 2) / (len(hz) - 1)
    lo = max(int(np.searchsorted(hz, LOW_HZ)), 1)
    ids = band_index(rate)
    counts = np.bincount(ids[ids >= 0], minlength=BANDS)
    hb = high_bins(rate)
    out = spec.copy()
    for t in np.nonzero(needs)[0]:
        cut = int(np.clip(round(bw[t] / resolution), 1, len(hz) - 1))
        start = cut + 1
        width = start - lo
        if width < 1 or start >= len(hz):
            continue
        ks = np.arange(start, len(hz))
        source = lo + (ks - start) % width
        patch = spec[t, source] * np.exp(1j * np.pi * (ks - source) * t * 2 * HOP / FFT_SIZE)
        p_pow = np.square(np.abs(patch)) * CALIBRATION
        present = power[t, ks]
        if mode == "bin":
            want = 10 ** target[t, ks - hb[0]]  # ks >= start > lo == hb[0].
            fill = np.maximum(want - present, 0)
            gain = np.sqrt(fill / np.maximum(p_pow, 1e-30))
        else:
            gain = np.zeros(len(ks))
            kb = ids[ks]
            for b in np.unique(kb[kb >= 0]):
                sel = kb == b
                share = sel.sum() / max(counts[b], 1)  # Part of the band above the cutoff.
                want = 10 ** target[t, b] * share
                fill = want if mode == "band_deficit" else max(want - present[sel].sum(), 0.0)
                if gate_db is not None:  # Soft gate, as soundex-dsp EnvelopeFill::with_gate_db.
                    ratio = 10 * np.log10(max(fill, 1e-30) / max(present[sel].sum(), 1e-30))
                    fill *= float(np.clip((ratio - gate_db[0]) / (gate_db[1] - gate_db[0]), 0, 1))
                gain[sel] = np.sqrt(fill / max(p_pow[sel].sum(), 1e-30))
        out[t, ks] += np.minimum(gain, MAX_GAIN) * patch
    info = {"active_frames": int(needs.sum()), "frames": len(needs)}
    if return_spectrum:
        return out, info
    return wola(out, len(pcm)), info


def render(pcm, rate, mode, model=None, reference=None, gate_db=None, context=None):
    """[samples, channels]; each physical channel keeps independent state."""
    pcm = np.asarray(pcm, np.float64)
    outs, info = [], []
    for c in range(pcm.shape[1]):
        ref = None if reference is None else np.asarray(reference, np.float64)[:, c]
        y, i = fill_channel(pcm[:, c], rate, mode, model, ref, gate_db, context)
        outs.append(y)
        info.append(i)
    return np.stack(outs, 1), info
