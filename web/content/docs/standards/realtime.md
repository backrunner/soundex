---
title: Real-Time Contract
description: Lock-free audio callback isolation, fixed buffering disclosure, and experimental compute gating.
order: 5
---

# Real-Time Contract

Following `docs/realtime-standard.md` inside `soundex-core`:

1. **Zero Callback Blocking**: Audio callbacks (`RealtimeProcessor::process`) perform zero heap allocations, zero mutex locks, and zero direct model inference calls. Inference runs asynchronously on a dedicated worker thread via bounded `rtrb` lock-free ring buffers.
2. **Fixed Timeline & Dry Fallback**: Added adapter delay is fixed at **256 frames per channel** (`5.333 ms` at `48 kHz`, `5.805 ms` at `44.1 kHz`). Late or unavailable worker results seamlessly substitute time-aligned dry audio without shifting the output timeline.
3. **Channel Isolation & Reset**: Left and right channels maintain independent STFT and GRU history (`2`-channel batches share model calls while keeping per-channel states isolated). Silence frames still advance stateful history; stream resets clear all states cleanly.
4. **Latency Disclosure**:
   - **Experimental Compute Budget**: Model + DSP execution must remain `< 5.0 ms/hop` while keeping pace with the hop period (`2.667 ms` at `48 kHz / 128`).
   - **Reported Separation**: The Audio Lab always separates worker/DSP compute timing from the fixed `256`-frame adapter buffer delay.
