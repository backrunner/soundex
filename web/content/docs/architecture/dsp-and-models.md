---
title: DSP and Native Models
description: STFT framing, bounded GRU envelope prediction, PCG32 hole fill, and P121 learned stereo stage.
order: 4
---

# DSP and Native Models

## Framing & Crossover

All low-latency models share a causal analysis/synthesis frontend in `soundex-dsp` and `soundex-core`:

- **Window & STFT**: `256`-sample Hann window with `128`-sample hop (`5.333 ms` window, `2.667 ms` hop at `48 kHz`).
- **Bandwidth Detector**: Tracks the upper edge above `-60 dB` relative to peak bin energy (`min_bandwidth_ratio = 0.85`) to trigger enhancement cleanly on truncated lossy audio while passing wideband lossless audio untouched.
- **Crossover & Limiting**: `1000 Hz` transition blend preserving low frequencies untouched, paired with `SmoothKnee` limiting at `0.95` ceiling.

## Native `.sxenv` Pipeline (`p123-full-chain-s1.sxenv`)

An `.sxenv` binary container stores SHA-256 verified JSON headers and `f32` causal GRU weights:

1. **Envelope Prediction (P115-A Bounded `256/32`)**: Staggered dual GRU instances reset every `256` hops and crossfade in `log10` space to prevent long-stream drift over sustained playback.
2. **Retained-Band Hole Fill (P122)**: Reuses predicted sub-cutoff band energy in spectral cells more than `10 dB` below expected level using a deterministic per-channel `PCG32` noise generator.
3. **Learned Stereo Stage (P121)**: Reads optional `stereo_fill` headers (`235,809` parameters; total `455,106` parameters) and predicts `log10` mid/side deficit across sub-cutoff bands, feeding a `9`-hop delayed-mid decorrelator (`DELAY_HOPS`) gated over `[0, 6] dB`.
4. **Compute & Parity**: Native `soundex-stream-eval` matches the Python proxy within `0.003 dB` missing-band ERB RMS and `0.002 dB` treble width error on checked `64 s` `p115-00` excerpts at `0.316–0.334 ms/hop`.
