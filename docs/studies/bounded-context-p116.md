# P116 bounded GRU context on long streams

[P114](envelope-diagnosis-p114.md) left a 5-6 dB gap between the learned
envelope and the reference-deficit fill. P116 asks where the gap between
TRAIN-side validation and the native panel arises. It then tests a deployment
change that needs no training: bounding the GRU state age to the context the
model was trained on.

No training, default, release or listening decision follows.

## Diagnosis (zero training)

All diagnostics use the preserved P113 endpoints. The panel diagnostics use
only the already-exposed P112 (electronic) and P113 (multi-genre) panels.

**1. The per-frame objective is not the main cause.**
`training/scripts/diagnose_window_bias_p116.py` compares per-frame errors (the
P113 L1 dB objective) with errors integrated over P107-sized windows (16
128-hop frames, hop 4). The data are 256-frame segments of the TRAIN-side
validation split, in the removed bands only.

| Seed | Frame bias | Frame RMS | Window bias | Window RMS | Reference Jensen gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | +0.47 | 7.06 | -0.71 | 5.80 | 2.22 |
| 2 | +0.49 | 7.06 | -0.66 | 5.83 | 2.22 |

The panel codecs alone (MP3 64, AAC 96, Vorbis q3) give a window bias of
-0.8 to -1.7 dB and a window RMS of 6.1-7.2 dB. On the native panel the same
models reach about -5.8 dB bias and 10.5 dB ERB RMS. Within-window fluctuation
(a 2.2 dB Jensen gap) is real, but the model partly compensates for it.

**2. Unbounded state drifts during long streams.**
`training/scripts/diagnose_stream_p116.py` runs the same models in the
training feature domain on exposed panel audio in three ways:
- as deployed: one GRU stream over the whole input;
- `reset224`: restarted every 224 frames with a 32-frame warmup, matching the
  256-frame training segments;
- `bounded256`: the P116 design below.

Restarting removes 0.5-0.8 dB of rendered ERB RMS on the 10-s panels (P113
seed 1: 10.50 to 9.98/9.92 dB; P112: 11.42 to 10.66/10.46 dB). The streamed
proxy reproduces the native P113 and P114 scores exactly.

The drift grows with stream position. On 64-s excerpts of the 40 exposed works
(same three codecs), window bias / RMS in dB:

| Part | Seed 1 stream | Seed 1 bounded | Seed 2 stream | Seed 2 bounded |
| --- | --- | --- | --- | --- |
| 0-8 s | -3.70 / 8.58 | -2.95 / 8.23 | -4.90 / 9.10 | -2.82 / 8.17 |
| 16-24 s | -5.19 / 9.60 | -3.50 / 8.61 | -8.86 / 11.81 | -3.56 / 8.59 |
| 32-40 s | -5.39 / 9.66 | -3.30 / 8.20 | -9.85 / 12.51 | -3.35 / 8.18 |
| 56-64 s | -5.39 / 9.76 | -3.03 / 8.26 | -10.29 / 13.03 | -3.24 / 8.44 |

The model was trained only on 256-frame (0.68 s) segments and has never seen
an older state. Seed 1 drifts down by about 1.7 dB and then stabilizes. Seed 2
keeps falling for the whole minute. Bounded context stays flat at the
training-length level in both seeds.

**Scope consequence.** Every P107-P113 native score came from 10-s clips. Those
clips understate the deployed error of unbounded envelope streams over
realistic playback lengths.

## Change under test

`context_period_frames = 256` in the `.sxenv` header (commit `628408b`) runs
two GRU instances per physical channel:
- each restarts from a zero state every 256 hops;
- the instances are staggered by 128 hops;
- their log10 band outputs are crossfaded linearly.

The weight is 0 for state ages below 32, ramps to 1 at age 128, holds for 32
hops, and ramps to 0 at age 256. The two weights always sum to one, so only
ages 32-255 contribute, which are exactly the ages the training segments
supervised. Both instances step on every hop, giving a constant cost, and all
buffers are preallocated. Artifacts without the field behave as before.

The constants (256, 32) are the P113 `segment_frames` and `warmup_frames`, not
values fitted to any panel. Weights are unchanged: the bounded artifacts carry
the P113 payloads byte for byte.

The Python proxy (`envelope_fill.predict_bounded`) is tested against explicit
frame-by-frame two-instance stepping, causality and bounded memory. Rust tests
cover:
- header validation;
- the weight and age schedule;
- dry warmup and equality with the unbounded stream before the first stagger;
- reset determinism;
- zero allocation across restarts and crossfades.

The full workspace passed in a clean worktree (150 tests, 1 ignored).

## Panel and registration

`training/scripts/reserve_panel_p116.py` reserved 24 new works
(`data/runs/reserved-panel-p116-20261129/`). They:
- pass the rights screen;
- are isolated by the P88 rule from every history file and every catalog,
  including the P112-P115 panels;
- last at least 90 s;
- exclude the 107 works and four authors proposed for P115 training, so the
  P115 pool is unaffected.

There are six works each of electronic, ambient, rock and unlabeled, from 18
authors. Several authors (Sciurid, Bordo, Meho, Lee Rosevere, Mescaline
Sessions) also appear in earlier panels, so the panel is source-disjoint but
not artist-independent. Classical, jazz, folk, blues, country and hip hop are
absent.

Pairs follow the P87/P88/P112 preparation (MP3 64, AAC 96, Vorbis q3,
identity) with a 64-s scored excerpt. Every residual alignment is at most 1
sample.

The rules, artifacts and a binary built at commit `5ea87c9` were frozen in
`data/runs/bounded-context-p116-20261129/registration.json` before any P116
audio was prepared:
0. **Precondition** (exposed P113 panel): native bounded recording means
   within 0.1 dB of the bounded proxy through SmoothKnee, and the rebuilt binary
   reproduces the preserved P113 stream renders.
1. **Primary, state policy:** in both seeds, bounded minus stream ERB RMS has a
   paired recording-bootstrap interval below zero, and clean preserved LSD is
   not an increase.
2. **Candidate:** in both seeds, bounded ERB RMS below the native P74 parent
   (interval below zero), and clean preserved LSD versus P74 not an increase.
3. **Runtime:** bounded worker processing max below 2.0 ms per hop at 48 and
   44.1 kHz stereo.

## Results

**Precondition: met.** Native minus proxy recording means are +0.00001/+0.00006
dB (ERB RMS) and +0.0004/+0.0005 dB (clean LSD). Waveform error-to-signal is
-127 dB median and -57 dB worst. The worst cases (AAC/MP3 on two works) show
the same deviation in the unchanged stream path (-60.6/-61.9 dB): shared
float32 detector/fill rounding, not the bounded logic. The rebuilt binary's
stream renders equal the preserved P113 renders bit for bit.

Recording-equal means on the P116 panel (24 recordings, 64 s each):

| Path | Missing LSD | ERB RMS | ERB bias | Temporal corr | Paired preserved LSD | Clean preserved LSD | Clean HF error dBFS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Untreated | 33.10 | 38.76 | -35.87 | 0.319 | 7.33 | 0.00 | - |
| P74 parent (native) | 15.59 | 14.33 | -10.00 | 0.497 | 8.05 | 0.47 | -92.7 |
| P113 stream, seed 1 | 13.27 | 11.13 | -6.53 | 0.509 | 7.81 | 0.64 | -101.4 |
| **P113 bounded, seed 1** | **13.00** | **10.66** | -5.44 | 0.532 | 8.06 | 0.89 | -100.8 |
| P113 stream, seed 2 | 14.80 | 13.01 | -9.31 | 0.512 | 7.77 | 0.59 | -101.7 |
| **P113 bounded, seed 2** | **12.84** | **10.41** | -5.24 | 0.535 | 8.15 | 0.67 | -101.2 |

Contrasts (95% paired recording bootstrap; adverse recordings out of 24):

| Contrast | ERB RMS | Missing LSD | Paired preserved LSD | Clean preserved LSD |
| --- | --- | --- | --- | --- |
| Bounded - stream, seed 1 | -0.46 [-0.98, +0.02], 10 | -0.27 [-0.63, +0.07] | +0.25 [-0.02, +0.68] | +0.24 [-0.02, +0.58] |
| Bounded - stream, seed 2 | -2.60 [-3.39, -1.74], 3 | -1.96 [-2.76, -1.19] | +0.38 [+0.01, +0.95] | +0.08 [-0.02, +0.26] |
| Bounded - P74, seed 1 | -3.67 [-5.20, -2.31], 2 | -2.58 [-3.63, -1.72] | +0.01 [-0.53, +0.38] | +0.42 [-0.07, +1.02] |
| Bounded - P74, seed 2 | -3.92 [-5.50, -2.52], 0 | -2.75 [-3.85, -1.88] | +0.10 [-0.37, +0.51] | +0.21 [-0.15, +0.71] |
| Stream - P74, seed 1 | -3.21 [-4.93, -1.69], 4 | -2.32 [-3.50, -1.35] | -0.24 [-1.09, +0.27] | +0.18 [-0.10, +0.64] |
| Stream - P74, seed 2 | -1.32 [-3.34, +0.52], 12 | -0.79 [-2.29, +0.58] | -0.28 [-1.13, +0.20] | +0.13 [-0.16, +0.59] |

**Rule 1: not met.** Seed 2 meets it. For seed 1 the ERB RMS interval crosses
zero (upper bound +0.02 dB). The ten adverse seed-1 recordings include four of
the six ambient works (largest +1.40 dB on an unlabeled work and +1.25 dB on
an ambient work). Their bias barely changes (ambient -10.41 to -10.30 dB), so
the loss there is in shape or timing, not level. No constant or rule was
changed after scoring.

**Rule 2: met in both seeds.** Bounded ERB RMS is 3.7-3.9 dB below the native
P74 parent with intervals below zero, and clean preserved LSD versus P74 is not
an increase.

**Reported.**
- **Streaming seed 2 no longer beats P74 on long streams.** It does not resolve
  against P74 on 64-s streams (-1.32 [-3.34, +0.52], 12/24 adverse), although it
  met P113's rule on 10-s clips. Bounded context restores a resolved advantage
  and removes the seed spread (10.66 vs 10.41 dB, against 11.13 vs 13.01 dB).
- **Seed-2 gain grows along the excerpt.** Bounded minus stream ERB RMS by
  16-s part:

  | Part | Seed 1 | Seed 2 |
  | --- | --- | --- |
  | 1 | -0.68 [-1.57, +0.02] | -1.58 [-2.20, -0.94] |
  | 2 | -0.41 [-0.94, +0.12] | -2.46 [-3.49, -1.38] |
  | 3 | -0.10 [-0.70, +0.48] | -2.97 [-3.93, -1.97] |
  | 4 | -0.32 [-0.84, +0.18] | -3.08 [-4.02, -2.12] |

- **Tradeoffs.** Missing-band bias rises by +1.1/+4.1 dB (still -5.2 to -5.4
  dB, under-filled), and temporal correlation rises by +0.02. Paired preserved
  LSD rises by +0.25/+0.38 dB; seed 2's interval lies entirely above zero.
  Clean preserved LSD rises by +0.24/+0.08 dB versus stream (intervals cross
  zero). Clean HF error stays about 8 dB below P74 in absolute dBFS. The extra
  fill energy costs a little in the retained band and in clean preservation.
- **Per codec** (ERB RMS, P74 / bounded seeds 1-2): AAC 96: 14.91 / 10.46,
  10.21. MP3 64: 15.03 / 10.91, 10.87. Vorbis q3: 13.06 / 10.61, 10.15.
- **Per genre** (6 works each, descriptive), P74 / stream / bounded:

  | Genre | P74 | Stream s1 / s2 | Bounded s1 / s2 |
  | --- | ---: | --- | --- |
  | Electronic | 13.23 | 12.54 / 14.83 | 11.04 / 11.20 |
  | Rock | 11.82 | 10.39 / 11.88 | 9.92 / 9.73 |
  | Unlabeled | 13.06 | 9.24 / 11.07 | 8.99 / 8.47 |
  | Ambient | 19.22 | 12.33 / 14.26 | 12.70 / 12.24 |

  Electronic, where P112-P114 found no resolved advantage for unbounded
  envelope models, moves furthest. The genre tables are descriptive only.

**Rule 3: compute met; availability failed in one bounded case.** Settings:
realtime bench in the clean worktree, 60 s per case, SmoothKnee, worker
realtime requested, producer realtime not requested (as P110). One run each,
seed 1 artifacts.

| Case | Bounded max / p99 processing | Stream max / p99 processing | Bounded miss ratio (burst) | Stream miss ratio |
| --- | --- | --- | --- | --- |
| 44.1 kHz mono | 461 / <=325 us | 249 / <=200 us | met | met |
| 44.1 kHz stereo | 546 / <=425 us | 471 / <=300 us | **0.145% (14.5 ms), failed** | met |
| 48 kHz mono | 463 / <=275 us | 257 / <=250 us | met | met |
| 48 kHz stereo | 926 / <=550 us | 516 / <=475 us | met | met |

Bounded context roughly doubles the GRU work (two instances), giving a worst
case of 0.93 ms per hop against a 2.67 ms hop and the 2.0 ms registered
limit. There are zero processing overruns in every case, and every case meets
the 8 ms added-latency target with continuous output.

The 44.1 kHz stereo bounded case exceeded the 0.1% worker-miss policy (30
misses). Its processing peak stayed at 0.55 ms. The misses came with 15 late
producer hops, 6 queue overflows and queue waits up to 1.7 ms: host scheduling
of the simulated producer, as in P110, though the stream run of the same case
passed. Recorded as a runtime availability failure; no rerun was made to
obtain a pass. The fixed 256-frame buffer (5.8 ms at 44.1 kHz) is unchanged.

## Interpretation

The unbounded envelope GRU is outside its training distribution after about
0.7 s of playback, and its missing-band level then drifts down. How much
depends on the seed: P113 seed 2 loses its resolved advantage over the P74
parent within a minute. Holding the state age to the trained range removes the
drift and the seed spread at no training cost, and both seeds then beat P74 by
3.7-3.9 dB on 64-s streams of this panel. Scores from different panels are
not comparable, so this is not a ranking against earlier studies.

The registered state-policy rule still failed. For seed 1, which drifts least,
the gain over streaming is unresolved, ambient works are often adverse, and
the extra fill slightly raises preserved-band and clean-input LSD. The
evidence covers one 24-work panel with no classical, jazz or hip hop, two
seeds of one model, and no listening. Bounded P113 is the leading experimental
envelope configuration. P74 remains the preserved native reference.

## Next steps

- **Training-side context.** Train with carried state (truncated
  backpropagation over consecutive segments of long crops), against a matched
  restart-per-segment control on the same data. Score both streaming and
  bounded on newly reserved long excerpts. This tests whether the model can
  use more than 0.7 s of history rather than merely tolerate it.
- **Long-stream evaluation by default.** New envelope studies should score at
  least 60-s excerpts and report drift by position. 10-s clips cannot see this
  failure.
- **Listening.** Build a blinded long-excerpt pack (bounded, stream, P74,
  untreated, reference) including clean input. The crossfade has no audible
  check yet.
- **P115** still awaits maintainer acceptance of the 107 proposed expansion
  works. Its panels (P114, P115) were not touched here.

## Evidence

- Diagnostics: `data/runs/window-bias-p116-20261129/`,
  `data/runs/stream-diagnosis-p116-20261129/`,
  `data/runs/bounded-dev-p116-20261129/` (exposed panels, development only).
- Panel: `data/runs/reserved-panel-p116-20261129/`.
- Study: `data/runs/bounded-context-p116-20261129/`:
  - `registration.json`, `artifacts/`, `bin/`;
  - `correspondence.json` and its records;
  - `panel/`, `renders/`, `records.jsonl`, `summary.json`, `contrasts.json`;
  - `runtime/`.
- Code: `training/scripts/run_bounded_context_p116.py`,
  `training/scripts/reserve_panel_p116.py`,
  `training/scripts/diagnose_{window_bias,stream}_p116.py`,
  `training/evaluation/envelope_fill.py`, `crates/soundex-core/src/envelope.rs`,
  `crates/soundex-core/src/channel.rs`.
