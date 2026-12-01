---
title: Overview
description: Architecture, engineering goals, and navigation across the SoundEx native DSP engine, interactive workbench, and ABX evaluation workflow.
order: 1
---

# SoundEx Overview

SoundEx restores missing or damaged high-frequency content and collapsed treble stereo width in lossy compressed audio while preserving the surviving low band verbatim.

Rather than applying a static treble shelf, the native pipeline inspects incoming spectra frame by frame (`256`-sample Hann STFT, `128`-sample hop) and reconstructs:

1. **Missing high-band envelopes** above the detected codec cutoff using the bounded-context (`256/32`) P115-A causal GRU in `.sxenv` native format.
2. **Retained-band spectral holes** below the cutoff using a gated PCG32 noise fill matched against PyTorch evaluation within `0.002 dB`.
3. **Collapsed treble stereo width** below the mid cutoff using the P121 learned 9-hop delayed-mid causal GRU (`DELAY_HOPS`, `[0, 6] dB` soft gate, SmoothKnee output limiting).

## Interactive Surfaces

- <a href="/workbench">Audio Lab</a> — Import WAV, FLAC, MP3, AAC/M4A, or OGG files (or load diagnostic clips), audition **Real-Time Stream Mode** over `RealtimeProcessor` with live latency and spectrum charts, or run **One-Shot Batch Mode** with full LTAS, spectrogram, and WAV download.
- <a href="/abx">Blind ABX Studio</a> — Execute the 27-trial P123 blinded listening evaluation (`abx-p123-20261201`) with an 8 ms equal-power crossfade player, persistent draft saving, JSON export, and server-side binomial unblinding upon completion.
- [Getting Started](/docs/getting-started) — Run the Rust server, SvelteKit frontend, and Rust CLI locally.
