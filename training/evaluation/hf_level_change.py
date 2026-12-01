"""Independent FP64 PCM diagnostics for signed HF envelope changes."""

import numpy as np

from evaluation.restoration_panel import SIZES


def change_components(wave, reference, rate):
    """Measure rise/fall errors and P89's exact midpoint power decomposition."""
    if (
        wave.ndim != 2
        or wave.shape != reference.shape
        or wave.shape[1] not in (1, 2)
        or len(wave) < 2 * max(SIZES)
        or rate not in (44100, 48000)
    ):
        raise ValueError("aligned mono/stereo PCM at the physical rate required")
    results = {}
    for size in SIZES:
        window = np.hanning(size + 1)[:-1]
        sides = np.full(size // 2 + 1, 2.0)
        sides[0] = sides[-1] = 1
        high = np.fft.rfftfreq(size, 1 / rate) >= 8000
        scale = np.sqrt(sides[high] / (size * (window @ window)))
        parts = []
        for pcm in (wave, reference):
            frames = np.lib.stride_tricks.sliding_window_view(pcm.T, size, axis=-1)
            mag = np.abs(np.fft.rfft(frames[:, :: size // 4] * window)[..., high]) * scale
            norm = np.linalg.norm(mag, axis=-1, keepdims=True)
            unit = np.divide(mag, norm, out=np.zeros_like(mag), where=norm != 0)
            signed = np.diff(norm, axis=1)
            level = signed * (unit[:, 1:] + unit[:, :-1]) * 0.5
            shape = (norm[:, 1:] + norm[:, :-1]) * 0.5 * np.diff(unit, axis=1)
            parts.append((signed, level, shape, np.diff(mag, axis=1)))
        (a, la, ua, da), (b, lb, ub, db) = parts
        level, shape = la - lb, ua - ub

        def power(x):
            return float(np.mean(np.sum(x * x, axis=-1)))

        values = {
            "level_rise_rms": power(np.maximum(a, 0) - np.maximum(b, 0)) ** 0.5,
            "level_fall_rms": power(np.minimum(a, 0) - np.minimum(b, 0)) ** 0.5,
            "level_change_power": power(level),
            "shape_change_power": power(shape),
            "change_cross_power": float(2 * np.mean(np.sum(level * shape, axis=-1))),
            "total_change_power": power(da - db),
        }
        if not np.isclose(
            values["total_change_power"],
            sum(
                values[k]
                for k in ("level_change_power", "shape_change_power", "change_cross_power")
            ),
            rtol=1e-11,
            atol=1e-24,
        ):
            raise ValueError("signed dynamics power fails midpoint identity")
        results[str(size)] = values
    return {k: float(np.mean([v[k] for v in results.values()])) for k in values}, results
