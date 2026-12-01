---
title: Workbench Guide
description: Using Real-Time Stream Mode, One-Shot Batch Mode, and Blind ABX Studio effectively.
order: 3
---

# Workbench Guide

## Real-Time Stream Mode (`/workbench`)

Real-Time Stream Mode streams `128`-frame interleaved hops through `soundex_core::RealtimeProcessor` on a monotonic hop-paced worker thread in `soundex-server` and delivers aligned Dry + Wet PCM frames alongside telemetry every 4 hops (~10.7 ms at 48 kHz) over `/api/stream/ws`.

Key instrumentation controls:

- **Audition Selector (`Wet / Dry / Delta`)** — Uses the 256-frame sample-aligned Dry delay buffer so switching between restored output (`Wet`), original input (`Dry`), and restoration residual (`Wet - Dry`) introduces zero phase offset or glitching.
- **Before/After Spectrum & Waterfall** — Displays calibrated PCM dBFS curves from `20 Hz` to Nyquist (`24 kHz`), shaded high-frequency restoration gain, vertical detected-cutoff marker, scrolling waterfall spectrograms, and the `8–14 kHz` Side/Mid stereo width readout.
- **Latency Timeline** — Plots per-hop worker compute (`ms`), p99 upper bound (`ms`), peak compute (`ms`), host callback execution (`us`), and queue wait (`us`) against the `2.667 ms` hop period (`48 kHz / 128`) and the `5.0 ms` experimental compute cap, while separating compute latency from the fixed `256`-frame (`5.333 ms`) adapter buffer delay.

## One-Shot Batch Mode (`/workbench`)

One-Shot Batch Mode runs `SoundExProcessor::process_buffer` unthrottled on the full imported buffer and produces:

- **LTAS Overlay** (`257` calibrated frequency bins) showing long-term spectral shape differences across the whole track.
- **Full-Track Spectrogram Comparison** (`160 × 96` log-frequency dBFS grids) for Before vs After inspection.
- **Metrics Table & WAV Export** — RMS/Peak dBFS, preserved low-band LSD (`<= 4 kHz`), `8–16 kHz` energy delta, `8–14 kHz` Side/Mid delta, real-time factor (`RTF`), and `16-bit` / `24-bit` / `32-bit float` WAV download.

## Blind ABX Studio (`/abx`)

Open <a href="/abx">Blind ABX Studio</a> when conducting human listening evaluations. All trial listings and audio transfers strictly withhold codec, system, and preset metadata until every trial is answered and unblinding is explicitly confirmed.
