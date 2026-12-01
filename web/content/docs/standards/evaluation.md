---
title: Evaluation Protocol
description: Protocol-v2 spectral/stereo rulers, reserved source isolation, and P123 blinded listening.
order: 6
---

# Evaluation Protocol

Prospective model evaluations follow `docs/evaluation-protocol.md`:

- **Matched Controls**: Candidate checkpoints are scored against paired original lossless references, untreated lossy inputs, and frozen parents under identical split, budget, and DSP limiting (`SmoothKnee`).
- **Multi-Ruler View**: High-band restoration (`missing_erb_rmse_db`, `missing_lsd_db`), surviving low/retained band fidelity (`preserved_lsd_db`, hole fraction), and treble stereo fidelity (`8–14 kHz` side/mid error, coherence error) are inspected together rather than relying on waveform SI-SDR alone.
- **Strict Source Disjointness**: Reserved `evaluation-catalog.jsonl` source audio and decoded PCM hashes are isolated across training and calibration steps.

## P123 Blinded A/B/X & Closer Pack (`abx-p123-20261201`)

The active `27`-trial P123 pack spans three physically selected categories (`stereo`, `holes`, `hf` across three distinct works each):

- **ABX Trials**: Compare `X` against `A` and `B` (`reference` vs `untreated`) to establish codec damage audibility.
- **Closer-to-Reference Trials**: Select which of `A` or `B` lies closer to `R` (`new` vs `untreated`, and `new` vs `envelope_only`).
- **Statistical Scoring**: Responses are persisted locally and scored with exact binomial probabilities overall, per category, and stratified by confidence (`low`, `medium`, `high`).
