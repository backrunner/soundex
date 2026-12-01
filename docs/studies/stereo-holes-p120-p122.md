# P120-P122 treble stereo width and retained-band detail

The listener's recurring words in the [P118 session](cross-source-tail-p118.md)
were "space" and "detail". Section 6 of that report found their physical
counterparts:
- codec channel coupling collapses the retained 8-17 kHz stereo image;
- codecs leave 14-25% of retained-band cells more than 10 dB short.

Neither P74 nor the envelope restores either. These studies address both, in
the order agreed with the maintainer: (a) stereo, (b) holes, (c) listening.
Everything here is development work on already-exposed panels unless stated;
no default, release or listening decision follows.

## Rulers (registered first, commit `0307c4b`)

`training/evaluation/stereo_detail.py` (`soundex-stereo-detail-v1`) was fixed
before any candidate existed, with tests. It uses the P107 grid (2048/512,
calibrated PCM units) and reports:
- per-band side/mid energy-ratio error and inter-channel coherence error
  against the lossless reference, with the reference side level in dBFS;
  bands with reference side weaker than -90 dBFS are undefined;
- the mean absolute errors over bands from 4 kHz up;
- the retained-band hole fraction (cells between 4 kHz and the P107
  missing-region start that are more than 10 dB below the reference) and
  their mean shortfall.

## (a) Treble stereo restoration

### P120: zero-training rule

`training/evaluation/stereo_fill.py` works on the deployment grid after the
envelope fill:
- mid (L+R)/2 is never changed;
- in half-ERB bands from 4 kHz up, side energy is restored toward the side/mid
  ratio of the intact 1.5-4 kHz anchor, causally smoothed over 100 ms and
  capped at 0 dB;
- bands are restored only where their own smoothed ratio has collapsed below
  the anchor (soft gate on collapse depth);
- the missing side is synthesized from mid delayed by a fixed, seeded 2-8 hops
  per band (pseudo-stereo), with gain capped at the delayed mid's level.

Tests cover mono compatibility, causality and gating. An oracle variant uses
the reference's own side energy as the target.

Development results, envelope + stereo minus envelope only. The panel is the
exposed P115/P114 set: 120 paired cases and 40 clean, 64-s proxy renders
through SmoothKnee, recording bootstrap.

| Gate | Vorbis q3 width error | MP3 64 | AAC 96 width | Clean input |
| --- | --- | --- | --- | --- |
| [3, 9] dB (first) | **-1.96 [-3.13, -0.75]** | retained LSD -0.48, ERB -0.45 | +0.77 (wider) | **width +1.28, LSD +0.67 [+0.43, +0.99]** |
| [21.5, 27.5] dB (TRAIN-calibrated) | -1.09 [-1.83, -0.38] | ERB -0.25 | +0.52 (wider) | width +0.36, LSD +0.075 [+0.02, +0.15] |
| Oracle target | width error 5.43 to 2.45 | 2.93 to 2.47 | 2.28 to 2.39 | unchanged |

The [21.5, 27.5] dB gate was set by a rule stated before running
(`training/scripts/calibrate_stereo_gate_p120.py`): the 99th percentile of
clean-input collapse depth on 160 TRAIN works. Clean collapse depth there was
p90 6.4 dB and p99 21.4 dB.

**Finding.** The synthesis works: the oracle halves Vorbis width error and
leaves clean input untouched. The problem is detection. Neither zero-training
statistic separates codec coupling from naturally narrow treble:

| Statistic | Codecs | Clean input |
| --- | --- | --- |
| Energy-ratio collapse depth, median | MP3 64: 16 dB; Vorbis q3: 17 dB | 0 dB, but p99 21 dB |
| Side-versus-mid bandwidth gap (`explore_side_bandwidth_p120.py`), median | at or below clean in most codecs | 1.06 kHz (p90 9.1 kHz) |

### P121: learned side predictor (training)

`training/scripts/run_stereo_ms_p121.py` and
`training/models/stereo_predictor.py` (commit `16d05ba`):
- a causal GRU (128 x 2) reads per-bin mid and side log power relative to the
  mid loudness reference;
- it predicts, per half-ERB band from 4 kHz, the reference side energy the
  input lacks;
- supervision covers only bands whose mid survived the codec (input mid at
  least -10 dB of reference), so missing bands stay with the envelope fill;
- 25% lossless identity inputs must predict no deficit;
- data are the rights-accepted P115 works through all nine codecs (65,366
  segments of 256 frames), with the P113 recipe at 65,536 updates and seeds 1
  and 2.

**Learning rule: met.** Side-deficit validation error fell from 54.3/52.8 to
10.88/10.84 dB on degraded input, and from 69.0/67.6 to 2.91/2.88 dB on
lossless input (235,809 parameters, 2.4 h per seed).

**Deployment (proxy).** `stereo_fill.predict_side_deficit` and
`restore_learned` run as follows:
- the side deficit is predicted from the codec input's mid/side spectra with
  bounded context 256/32;
- the target is input side plus the predicted deficit; what the envelope- and
  hole-filled spectra still lack is restored in bands wholly below the mid
  detector's cutoff, after warmup;
- the envelope soft gate [0, 6] dB and the P120 delayed-mid synthesis are
  reused.

Development results, minus envelope + holes, on the same exposed renders
(`scripts/diagnose_stereo_learned_p121.py`). Seed 1; seed 2 agrees within
0.04 throughout.

| Set | Width error | Coherence error | Retained LSD | Missing ERB RMS |
| --- | --- | --- | --- | --- |
| All paired | **-0.53 [-0.76, -0.33]** | -0.009 [-0.014, -0.005] | -0.14 [-0.19, -0.10] | -0.05 |
| Vorbis q3 | **-1.52 [-2.18, -0.94]** | -0.025 | -0.19 | -0.02 |
| MP3 64 | -0.12 [-0.19, -0.06] | -0.003 | -0.17 | -0.09 |
| AAC 96 | +0.04 [+0.02, +0.06] | +0.001 | -0.05 | -0.03 |
| Clean input | +0.07 [0.00, +0.20] | 0.000 | +0.001 | - |
| (Calibrated rule, all / clean) | -0.17 / +0.36 | 0.000 / +0.004 | -0.04 / +0.075 | -0.04 |

The learned stage beats the rule on every ruler and leaves AAC and lossless
input essentially alone.

Cumulative development effect, from P119's confirmed envelope-only candidate
to envelope + holes + learned stereo:

| Ruler | Envelope only | Full chain | Reference points |
| --- | ---: | ---: | --- |
| Retained-band LSD | 7.96 | 7.44 | untreated and P74: 7.69 |
| Missing ERB RMS | 10.35 | 9.69 | |
| Holes | 13.3% | 11.2% | |
| Width error | 3.55 | 2.94 | |
| Width error, Vorbis q3 | 5.43 | 3.83 | |

Clean input stays at 0.50 dB retained LSD. Fresh-panel confirmation remains
pending.

**Native port.** The optional `.sxenv` header `stereo_fill` and appended
`StereoGatedCausalGru` weight payload embed the P121 learned side predictor in the
Rust stream (`soundex-dsp::stereo::{DELAY_HOPS, StereoLayout, StereoFill}` and
`soundex-core::processor::StereoProcessorStage`), exported to
`data/preserved/p123-envelope-holes-stereo/p123-full-chain-s1.sxenv` (455,106
parameters: 219,297 envelope + 235,809 stereo). The 9-hop delayed-mid ring
buffer advances on every hop per stereo channel pair and applies `[0, 6]` dB
gated side energy to bands wholly below `cut` (`gain <= 1.0`). Across four
64-s exposed `p115-00` cases (Vorbis q3, MP3 64, AAC 96, clean identity),
release `soundex-stream-eval` matches the Python proxy within 0.002 dB on
treble width error, 0.0001 on coherence error, 0.003 dB on missing-band ERB
RMS, and 0.002 dB on retained LSD, at 0.316–0.334 ms/hop compute (2.667 ms hop
period at 48 kHz / hop 128). Native unit tests and proxy parity tests run in
`soundex-dsp`, `soundex-core`, and `training/tests/test_stereo_native_parity.py`.

## (b) Retained-band hole filling (P122)

`training/evaluation/hole_fill.py` uses no training. The envelope model already
predicts the missing energy of every band from 4 kHz up, and the fill
discarded it below the detector cutoff:
- for bands wholly below the cutoff, that energy passes the envelope soft gate
  ([0, 6] dB);
- it is placed only in cells more than 10 dB below the band's expected
  per-bin level, the ruler's hole definition, in proportion to their
  shortfall;
- the source is noise.

Development results, envelope + holes minus envelope only (same exposed
renders):

| Set | Holes | Retained-band LSD | Missing ERB RMS | Missing LSD |
| --- | --- | --- | --- | --- |
| All paired | -1.4 pts [-1.7, -1.1] | **-0.38 [-0.48, -0.29]** | **-0.61 [-0.79, -0.46]** | -0.31 |
| MP3 64 | -4.0 pts | **-1.08 [-1.32, -0.83]** | **-1.63 [-2.03, -1.24]** | -0.84 |
| AAC 96 / Vorbis q3 | -0.2 / -0.1 pts | -0.04 / -0.03 | -0.16 / -0.05 | -0.05 / -0.04 |
| Clean input | 0.0000 | +0.003 | - | - |

Hole filling reverses the envelope's retained-band cost: retained LSD is 7.57
dB, against 7.69 untreated and 7.96 for envelope only. It also improves
missing-band error, because the detector cutoff often lies above the P107
missing-region start, and hole filling now covers that gap.

**Native port** (commit `ba67e5e`). The optional `.sxenv` header `hole_fill`
(gate, hole depth, seed) enables it in the Rust stream (`soundex-dsp`
`EnvelopeFill::with_hole_fill`). Noise comes from a PCG32 generator,
bit-identical to `training/evaluation/pcg32.py` and checked against the
reference sequence. It is seeded per physical channel and reseeded on reset,
and the proxy skips the 32 warmup hops as the stream does.

Native and proxy scores agree within 0.002 dB (retained LSD, ERB RMS) and
0.0003 (hole fraction) on 8 exposed cases. Waveforms are not bit-identical
(error-to-signal -33 to -76 dB): float32/float64 decisions at a gate or hole
threshold occasionally take a different branch and shift the shared noise
sequence. Native tests cover the generator, gating, untouched intact bins,
reset determinism and header validation.

## (c) Listening: P123 blinded A/B/X pack

`training/scripts/build_abx_p123.py` (commit `e9a8880`) wrote
`data/runs/abx-p123-20261201/listening/` (local, 27 trials). Selection
criteria were fixed before any stimulus and computed on the P118 window
(seconds-20 to seconds-10) of the exposed excerpts:

| Category | Criterion | Eligible |
| --- | --- | ---: |
| Treble stereo collapse | Vorbis q3 / MP3 64 with untreated 8-14 kHz side/mid at least 6 dB below the reference, reference side at least -60 dBFS | 20 |
| Retained-band holes | MP3 64 with hole fraction at least 0.15 | 36 |
| High-band loss | at least 10 dB deficit above 11 kHz, reference band at least -45 dB of program | 29 |

Three passages were chosen per category in seeded order, with distinct works.
For each passage:
- **ABX:** reference against untreated (is the damage audible?);
- **forced choice:** which is closer to the reference, the new chain against
  untreated, and the new chain against envelope only.

The new chain is envelope + holes + learned stereo, seed 1.

Checks:
- Every stimulus correlates at least 0.990 with its reference below 3 kHz.
- In each passage the new chain moves toward the reference on the targeted
  property, for example Vorbis treble side/mid -13.2 to -9.7 dB against the
  reference's -3.9.
- The page script parses.

Answers are pending.

## Evidence

- `data/runs/stereo-fill-dev-p120-20261201{,-v2}/`
- `data/runs/stereo-gate-calibration-p120-20261201/`
- `data/runs/side-bandwidth-p120-20261201/`
- `data/runs/stereo-ms-p121-20261201/`
- `data/runs/hole-fill-dev-p122-20261201/`
- `data/runs/hole-native-check-p122-20261201/`
- `data/runs/stereo-learned-dev-p121-20261201/`
- `data/runs/abx-p123-20261201/`
