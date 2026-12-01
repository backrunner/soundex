# P115 work diversity and capacity for the envelope predictor

[P113](envelope-scale-p113.md) trained on more crops of the same 235 works.
P115 asks two questions:
- whether more *distinct* works help at a matched segment and update budget;
- whether more capacity helps.

It became runnable when the maintainer accepted 107 expansion works
(2026-11-29, [rights record](../training-rights-screen.md)). No default, release
or listening decision follows.

## Design (registered before data generation)

`training/scripts/run_envelope_diverse_p115.py`, registration
`data/runs/envelope-diverse-p115-20261129/registration.json`.

**Pool.** 342 works:
- 235 reviewed TRAIN library works and 107 accepted expansion works;
- isolated from every evaluation catalog, including the P112-P116 panels.

The split holds 5% of each genre with at least 10 works out as validation:
326 train (223 library, 103 expansion) and 16 validation works.

Train genres: electronic 145, rock 45, classical 43, ambient 24, unlabeled 23,
folk 19, pop 10, jazz 5, blues 5, country 4, hip hop 2, funk 1. The additions
are all electronic, from four authors.

**Data.** Codec pairs are generated directly from the publisher originals
with the project codec and alignment code and recipe weights:
- 2-4 s crops, at 44.1 and 48 kHz;
- all nine non-held-out codecs;
- 132,356 training segments of 256 frames, matching P113's 132,298;
- no codec failures.

Sampling is genre-tempered: genre mass is proportional to the square root of
its work count.

**Arms.** The P113 recipe is otherwise unchanged (deficit target, 25%
identity, 65,536 updates, batch 64, final endpoints, seeds 1 and 2):
- **A:** `EnvelopePredictor('band', 128, 2)`, 219,297 parameters;
- **B:** hidden 192, 476,385 parameters.

Training took 3.5 h (A) and 4.8 h (B) on CPU. Final validation deficit error:
A 10.46 / 10.43 dB and B 10.40 / 10.32 dB (P113: 10.24 / 10.22 on its own,
different validation set).

**Evaluation clause.** It was amended after [P116](bounded-context-p116.md)
and before registration (commit `7c86073`):
- native rendering on 64-s excerpts of the fresh P115 (24 multi-genre) and
  P114 (16 electronic) panels;
- bounded context 256/32 as the primary deployment for the 256-frame-trained
  arms and for the P113 comparator;
- streaming reported.

The primary analysis uses the 38 rights-screen-passing works.

**Rules.**
1. **Work diversity:** arm A below bounded P113, pooled, in both seeds.
2. **Capacity:** B below A in both seeds.
3. **Candidate:** each arm below the native P74 parent on each panel, in
   both seeds, with clean preserved LSD not an increase.
4. **Runtime:** B bounded worker maximum below 2.0 ms per hop at 48 kHz stereo.

## Joint evaluation with P117

`training/scripts/run_long_evaluation_p117.py` registered the following
before any panel audio was prepared
(`data/runs/long-evaluation-p117-20261129/registration.json`):
- 20 frozen artifacts (streaming and bounded for P113, P115 A/B and P117);
- the frozen P116 renderer;
- the excerpt policy;
- the sensitivity subsets.

The excerpt policy is 64 s, or duration minus 4 s for shorter works (one P115
work, 32 s).

The P114 panel has an **artist-overlap limitation**: it was reserved before
the expansion review, and four of its works are by authors of the accepted
training works (Dafuqex, Humworks, epi-chord, Artificial.Music). The panel
works themselves are excluded from training, so it is source-disjoint but not
artist-disjoint for those four. Results without them are reported.

## Results

Recording-equal means, all works (24 + 16), native SmoothKnee:

| Path | P115 ERB RMS | P115 bias | P114 ERB RMS | P114 bias | P115 clean LSD | P114 clean LSD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untreated | 38.45 | -35.39 | 43.61 | -39.49 | 0.00 | 0.00 |
| P74 parent | 14.69 | -11.09 | 12.33 | -7.70 | 0.38 | 0.31 |
| P113 bounded, seed 1 / 2 | 11.21 / 10.87 | -6.45 / -6.38 | 9.95 / 9.78 | -4.69 / -4.62 | 0.75 / 0.66 | 0.42 / 0.52 |
| **A bounded**, seed 1 / 2 | 10.82 / 10.79 | -5.89 / -5.85 | 9.64 / 9.64 | -3.69 / -3.88 | 0.62 / 0.38 | 0.31 / 0.33 |
| B bounded, seed 1 / 2 | 10.84 / 11.07 | -6.00 / -6.33 | 9.49 / 9.54 | -3.65 / -3.81 | 0.62 / 0.55 | 0.35 / 0.33 |

Screen-passing works, paired 95% recording bootstrap (positive = worse):

| Rule | Seed 1 | Seed 2 | Verdict |
| --- | --- | --- | --- |
| 1. A - P113 (bounded), pooled | -0.36 [-0.66, -0.09], 16/38 | -0.10 [-0.38, +0.17], 12/38 | **not met** |
| 2. B - A (bounded), pooled | -0.04 [-0.17, +0.09], 15/38 | +0.14 [-0.09, +0.44], 23/38 | **not met** |
| 3. A - P74, P115 / P114 | -3.87 / -2.90 (both below zero) | -3.90 / -2.88 (both below zero) | met |
| 3. B - P74, P115 / P114 | -3.85 / -3.04 (both below zero) | -3.62 / -2.98 (both below zero) | met |
| 4. B bounded, 48 kHz stereo | max 1.80 ms per hop, 0 overruns | | met |

For rule 3, clean preserved LSD versus P74 has intervals crossing zero for
both arms, seeds and panels; the largest is +0.25 [-0.09, +0.87]. Rule 2
failed, so A is the preferred qualifying arm.

**Sensitivity.** Rule 1 on all works is -0.36 / -0.10, and -0.35 / -0.11
without the four accepted-author works. The small gain does not come from
artist overlap, and it is not concentrated on the electronic panel:

| Panel | Seed 1 | Seed 2 |
| --- | --- | --- |
| P115 | -0.39 [-0.73, -0.06] | -0.08 [-0.38, +0.29] |
| P114 | -0.29 [-0.79, +0.08] | -0.15 [-0.59, +0.24] |

**Streaming (reported).** Every 256-frame-trained model drifts when streamed
over 64 s:
- A streaming: 13.13 / 12.85 dB pooled;
- B seed 2 streaming: 17.46 dB (bias -13.7 dB);
- B bounded, for comparison: 10.30 / 10.46 dB.

A streaming minus P113 streaming is +1.63 [+1.04, +2.31] (seed 1) and -0.74
[-1.70, +0.11] (seed 2). Streamed comparisons mostly measure each endpoint's
drift.

**Runtime** (`runtime/realtime-p115B-1-bounded.json`): B bounded worker max
/ p99 is:

| Case | Max | p99 |
| --- | --- | --- |
| 44.1 kHz mono | 1.13 ms | <=1.10 ms |
| 44.1 kHz stereo | 2.19 ms | <=1.80 ms |
| 48 kHz mono | 1.12 ms | <=1.10 ms |
| 48 kHz stereo | 1.80 ms | <=1.53 ms |

There are zero processing overruns, and availability is met in all four
cases. The 44.1 kHz stereo maximum is outside the rule but still under that
case's 2.90 ms hop.

## Interpretation

Adding 103 distinct electronic works from four authors, at a matched budget,
gives at most a small, seed-dependent envelope gain (0.1-0.4 dB). It is not
resolved in both seeds and does not concentrate on electronic material.
Doubling hidden width does nothing measurable.

Both arms beat the P74 parent by about 3-4 dB on both fresh panels when
deployed with bounded context. They are level with the P113 recipe, the
previous leading configuration, and arm A is marginally better.

The envelope recipe appears limited by something other than work count
within this genre mix or GRU width, consistent with P114's finding that the
error is in band/frame distribution. A broader genre mix (not more electronic
from four authors) remains untested.

## Evidence

- `data/runs/envelope-diverse-p115-20261129/`: registration, cache
  provenance, training histories and endpoints.
- `data/runs/long-evaluation-p117-20261129/`: joint registration, artifacts,
  cases, renders, `records.jsonl`, `summary.json`, `contrasts.json`,
  `runtime/`.
