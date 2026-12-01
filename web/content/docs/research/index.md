---
title: Research Progress
description: Summary of milestones from bounded envelope confirmation (P119) through native P123 integration.
order: 7
---

# Research Progress

Key milestones leading to the SoundEx workbench and P123 pack:

- **P107–P115**: Formulated the causal half-ERB envelope prediction objective (`0.68 s` context), `[0, 6] dB` soft fill gate calibration, and expansion corpus training (`p115-A-1`).
- **P116–P119**: Identified unbounded GRU stream drift, introduced dual-instance staggered `256/32` bounded context reset, and confirmed `P119` on 32 never-scored works (`-2.38 / -2.21 dB` ERB RMS vs native P74 without clean degradation).
- **P120–P122**: Addressed treble stereo collapse (`8–14 kHz` side/mid deficit) and retained-band spectral holes (`> 10 dB` bin shortfalls).
  - **P122 Hole Fill** cut exposed retained LSD by `0.38 dB` (`1.08 dB` on MP3 64) and ported to native Rust within `0.002 dB`.
  - **P121 Learned Stereo** cut exposed treble width error by `0.53 dB` (`1.52 dB` on Vorbis q3) and retained LSD by `0.14 dB`; now ported natively in `.sxenv` (`0.316–0.334 ms/hop`).
- **P123 Listening**: Active `27`-trial blinded evaluation inside <a href="/abx">ABX Studio</a> tests human audibility and overall closeness to reference; fresh-panel confirmation remains pending.

Detailed per-study reports and failure registries remain maintained in the repository under `docs/research.md`, `docs/failed-experiments.md`, and `docs/studies/`.
