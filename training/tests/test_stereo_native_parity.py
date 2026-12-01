"""Verify P121 learned stereo `.sxenv` export and native Rust stream parity.
SPDX-License-Identifier: Apache-2.0
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from evaluation import envelope_fill as ef
from evaluation import hole_fill, missing_band, stereo_detail, stereo_fill
from evaluation.rust_bridge import read_sxa, write_sxa
from export_envelope import write
from models.envelope_predictor import FFT_SIZE, HOP, EnvelopePredictor, stft_power
from models.stereo_predictor import StereoPredictor
from scripts.run_envelope_native_p110 import smooth_knee

REPO = Path(__file__).resolve().parents[2]
STREAM_EVAL = REPO / "target/debug/soundex-stream-eval"


def _ensure_stream_eval() -> Path:
    if STREAM_EVAL.is_file() and os.access(STREAM_EVAL, os.X_OK):
        return STREAM_EVAL
    res = subprocess.run(
        ["cargo", "build", "--locked", "-p", "soundex-core", "--bin", "soundex-stream-eval"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not STREAM_EVAL.is_file():
        pytest.fail(f"failed to build soundex-stream-eval: {res.stderr}")
    return STREAM_EVAL


def _make_collapsed_stereo(rate: int, seconds: float = 2.0, seed: int = 11):
    rng = np.random.default_rng(seed)
    n = int(rate * seconds)
    t = np.arange(n, dtype=np.float64) / rate
    env = 0.4 + 0.6 * np.sin(2.0 * np.pi * 2.0 * t) ** 2
    common = 0.05 * rng.standard_normal(n) * env
    left_ref = common + 0.04 * rng.standard_normal(n) * env
    right_ref = common + 0.04 * rng.standard_normal(n) * env
    ref = np.stack([left_ref, right_ref], axis=1)

    hz = np.fft.rfftfreq(n, 1.0 / rate)
    sl = np.fft.rfft(left_ref)
    sr = np.fft.rfft(right_ref)
    mid = 0.5 * (sl + sr)
    # Collapse stereo above 6 kHz and truncate above 12 kHz.
    sl = np.where((hz >= 6000) & (hz < 12000), mid, np.where(hz >= 12000, 0.0, sl))
    sr = np.where((hz >= 6000) & (hz < 12000), mid, np.where(hz >= 12000, 0.0, sr))
    dry = np.stack([np.fft.irfft(sl, n), np.fft.irfft(sr, n)], axis=1)
    return ref, dry


def _run_rust(binary: Path, model_path: Path, dry: np.ndarray, rate: int, mode: str = "offline"):
    with tempfile.TemporaryDirectory(prefix="soundex-stereo-parity-") as td:
        root = Path(td)
        in_sxa = root / "in.sxa"
        out_sxa = root / "out.sxa"
        rep_json = root / "rep.json"
        write_sxa(in_sxa, dry.astype(np.float32), rate)
        cmd = [str(binary), str(model_path), str(in_sxa), str(out_sxa), str(rep_json), mode]
        if mode == "chunked":
            cmd.append("1,257,509")
        env = {
            **os.environ,
            "SOUNDEX_EVAL_ENHANCEMENT_MODE": "envelope",
            "SOUNDEX_EVAL_LIMITER_MODE": "smooth-knee",
        }
        subprocess.run(cmd, env=env, check=True)
        out_wav, out_rate = read_sxa(out_sxa)
        report = json.loads(rep_json.read_text())
        assert out_rate == rate
        return out_wav, report


@pytest.mark.parametrize("rate", [44100, 48000])
def test_native_p123_stereo_matches_python_and_chunked_mode(rate: int, tmp_path: Path):
    binary = _ensure_stream_eval()
    torch.manual_seed(7)
    env_model = EnvelopePredictor("band", hidden=16, layers=1).eval()
    st_model = StereoPredictor(hidden=16, layers=1).eval()
    # Bias outputs toward realistic deficit levels so envelope + hole + stereo all activate.
    with torch.no_grad():
        env_model.out.bias.fill_(-0.3)
        st_model.out.bias.fill_(-0.4)

    sxenv = tmp_path / "p123-fixture.sxenv"
    context = (32, 8)
    gate = (0.0, 6.0)
    header = write(
        env_model,
        "deficit",
        sxenv,
        warmup_frames=context[1],
        fill_gate_db=gate,
        context_period_frames=context[0],
        hole_fill={"gate_db": list(gate), "hole_db": 10.0, "seed": 122},
        stereo_model=st_model,
        stereo_fill={
            "warmup_frames": context[1],
            "context_period_frames": context[0],
            "gate_db": list(gate),
        },
    )
    assert "stereo_fill" in header

    ref, dry = _make_collapsed_stereo(rate)
    nat_offline, _ = _run_rust(binary, sxenv, dry, rate, "offline")
    nat_chunked, _ = _run_rust(binary, sxenv, dry, rate, "chunked")
    assert np.max(np.abs(nat_offline - nat_chunked)) < 1e-5

    # Python proxy reference (same stages as build_abx_p123.py)
    filled, inputs = [], []
    for c in range(2):
        pcm = dry[:, c].astype(np.float64)
        power, spec = stft_power(pcm)
        padded = np.concatenate(
            [np.zeros(FFT_SIZE - HOP), pcm, np.zeros(len(spec) * HOP - len(pcm))]
        )
        frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::HOP][: len(spec)]
        bw, needs = ef.detector(spec, frames, rate)
        target = ef.predict_bounded(env_model, power, rate, *context)
        out = ef.fill_channel(
            pcm,
            rate,
            "band_deficit",
            model=env_model,
            gate_db=gate,
            context=context,
            return_spectrum=True,
        )[0]
        filled.append(hole_fill.fill(out, power, target, needs, bw, rate, channel=c))
        inputs.append(spec)
    mid_pcm = dry.astype(np.float64).mean(1)
    mid_spec = (inputs[0] + inputs[1]) / 2
    padded = np.concatenate(
        [np.zeros(FFT_SIZE - HOP), mid_pcm, np.zeros(len(mid_spec) * HOP - len(mid_pcm))]
    )
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::HOP][: len(mid_spec)]
    bw_mid, needs_mid = ef.detector(mid_spec, frames, rate)
    deficit = stereo_fill.predict_side_deficit(st_model, inputs[0], inputs[1], rate, context)
    left, right = stereo_fill.restore_learned(
        filled[0],
        filled[1],
        inputs[0],
        inputs[1],
        rate,
        deficit,
        bw_mid,
        needs_mid,
        warmup=context[1],
    )
    py_wave = smooth_knee(np.stack([ef.wola(left, len(dry)), ef.wola(right, len(dry))], 1))

    # Compare post-warmup region (skip first 32 hops = 4096 samples)
    burn = 32 * 128
    nat_s = missing_band.score(nat_offline[burn:], ref[burn:], dry[burn:], rate)
    py_s = missing_band.score(py_wave[burn:], ref[burn:], dry[burn:], rate)
    nat_w = stereo_detail.width_scores(nat_offline[burn:], ref[burn:], rate)
    py_w = stereo_detail.width_scores(py_wave[burn:], ref[burn:], rate)

    assert abs(nat_w["width_abs_side_mid_error_db"] - py_w["width_abs_side_mid_error_db"]) < 0.02
    assert abs(nat_w["width_abs_coherence_error"] - py_w["width_abs_coherence_error"]) < 0.005
    assert abs(nat_s["preserved_lsd_db"] - py_s["preserved_lsd_db"]) < 0.02
    assert abs(nat_s["missing_erb_rmse_db"] - py_s["missing_erb_rmse_db"]) < 0.06

    # Clean full-band input remains essentially unchanged, and mono streams load cleanly.
    nat_clean, _ = _run_rust(binary, sxenv, ref, rate, "offline")
    clean_s = missing_band.score(nat_clean[burn:], ref[burn:], ref[burn:], rate)
    assert clean_s["preserved_lsd_db"] < 0.05

    mono_out, _ = _run_rust(binary, sxenv, dry[:, :1], rate, "offline")
    assert mono_out.shape == (len(dry), 1) and np.isfinite(mono_out).all()
