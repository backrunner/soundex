# P119 confirmatory test of the bounded envelope candidate

P116-P117 established bounded GRU context as the envelope deployment. P115's
registered rules preferred arm A among the qualifying arms. P118 found no
further envelope-model change supported by the evidence. P119 freezes that
configuration and tests it once, under rules registered before any audio, on
works never scored or trained on. No default, release or listening decision
follows on its own.

## Design

`training/scripts/run_confirmation_p119.py`; registration at commit `a93d662`
in `data/runs/confirmation-p119-20261129/registration.json`.

- **Candidate:** P115 arm A, seeds 1 and 2, `.sxenv` with
  `context_period_frames = 256`, gate [0, 6] dB. Re-verified by hash from the
  frozen `long-evaluation-p117-20261129` registration, with the frozen P116
  renderer and SmoothKnee. Comparators: native P74 parent, P113 bounded,
  untreated.
- **Panel:** `training/scripts/reserve_panel_p119.py` reserved 32
  rights-screened, P88-isolated works: rock, ambient, electronic and unlabeled,
  8 each, from 18 authors. Accepted training works and their authors are
  excluded. The panel is source-disjoint, not artist-independent: several
  authors appear on earlier panels, including four works by authors of
  P118-diagnosed tail recordings. No design used them.
- **Pairs:** P87/P88/P116 preparation (MP3 64, AAC 96, Vorbis q3, identity),
  with 64-s native excerpts.

**Rules.**
1. **Restoration:** in both seeds, ERB RMS below P74, with the interval below
   zero.
2. **Clean input:** in both seeds, clean preserved LSD versus P74 not an
   increase.
3. **Retained band:** paired preserved LSD versus P74 reported as a tradeoff,
   not a pass criterion. The exposed panels gave +0.27/+0.28 dB.
4. **Reported:** the remaining rulers, breakdowns and absolute missing-band
   levels.

## Results

Recording-equal means: 28 paired recordings with a defined missing region,
32 clean works.

| Path | Missing LSD | ERB RMS | ERB bias | Temporal corr | Paired preserved LSD | Clean preserved LSD | Clean HF dBFS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Untreated | 31.93 | 37.16 | -34.07 | 0.32 | 7.41 | 0.00 | - |
| P74 parent | 17.15 | 16.47 | -10.26 | 0.49 | 9.32 | 1.20 | -90.8 |
| P113 bounded, s1 / s2 | 14.96 / 14.95 | 13.78 / 13.76 | -7.50 / -7.41 | 0.52 | 9.21 / 9.31 | 1.52 / 1.40 | -99.9 / -100.1 |
| **Candidate, s1 / s2** | **15.21 / 15.36** | **14.01 / 14.17** | -7.02 / -6.89 | 0.52 | 9.45 / 9.52 | 1.13 / 0.90 | -100.4 / -101.8 |

Candidate minus P74, 95% paired recording bootstrap:

| Rule | Seed 1 | Seed 2 | Verdict |
| --- | --- | --- | --- |
| 1. ERB RMS | -2.38 [-3.64, -1.28], 5/28 adverse | -2.21 [-3.48, -1.11], 7/28 adverse | **met** |
| 2. Clean preserved LSD | -0.06 [-1.06, +0.78] | -0.29 [-0.91, +0.11] | **met** |
| 3. Paired preserved LSD | +0.13 [-0.27, +0.46] | +0.20 [-0.07, +0.45] | reported (crosses zero) |

**Reported, candidate minus P74:**
- Missing LSD: -1.88 [-2.84, -1.07] and -1.72 [-2.64, -0.89].
- Bias: +3.19 / +3.34, so the fill is less under-powered.
- Temporal correlation: +0.03 [+0.01, +0.05].
- Clean HF error: -9.7 / -11.0 dB, i.e. less high band added to lossless
  input in absolute dBFS.

**Reported, other comparisons.** Against P113 bounded, the candidate is
+0.28 [-0.17, +1.02] / +0.48 [-0.15, +1.33]: level, as P115 rule 1 found.
Over the excerpt (last minus first 16 s), -0.06 / +0.20 with intervals
crossing zero: no drift.

**Per genre** (ERB RMS, 8 works each):

| Genre | P74 | Candidate s1 / s2 |
| --- | ---: | --- |
| Ambient | 27.6 | 24.0 / 24.1 |
| Electronic | 12.3 | 10.7 / 10.5 |
| Rock | 13.0 | 10.1 / 10.0 |
| Unlabeled | 12.5 | 10.8 / 11.6 |

**Per codec:**

| Codec | P74 | Candidate s1 / s2 |
| --- | ---: | --- |
| AAC 96 | 17.0 | 14.0 / 14.3 |
| MP3 64 | 17.6 | 15.2 / 15.3 |
| Vorbis q3 | 14.9 | 13.3 / 13.3 |

## Counterexamples and limits

- **Weak-band under-fill (ambient).** The worst recordings are ambient works
  (Mescaline Sessions, Meho) whose reference missing band is near -68 dBFS;
  the candidate renders it 20-40 dB short. Large relative error at a low
  absolute level. P74 is also worst there.
- **Over-fill of band-limited masters.** In 8 of 89 cases the render exceeds
  the reference missing band by more than 6 dB. Six of them are works by La
  Agonia de Desear Existir, whose references are near -80 dBFS above the
  cutoff. There the candidate adds +13 to +35 dB, reaching about -45 to
  -50 dBFS. P74 over-fills the same cases by +11 to +35 dB, and seed 2 is the
  worst path on several. Restoration then adds high band the original never
  had. A bypass for band-limited masters is an open problem for both systems.
- **Undefined recordings.** Four electronic works have no contiguous missing
  region for at least one codec. Strict pairing leaves them undefined rather
  than scoring their favorable excerpts.
- **Scope.** One 32-work panel, four genres (no classical, jazz, folk, blues,
  country or hip hop), two seeds of one recipe. The panel is not
  artist-independent, and there are no listener ratings or real-device
  checks. Absolute ERB values differ by panel (this one has quieter ambient
  material), so only paired contrasts are comparable.

## Interpretation

The frozen bounded envelope candidate met both registered confirmatory rules
on works that no design decision touched. It restores the missing band
2.2-2.4 dB closer to the lossless reference than the native P74 parent in both
seeds, improves missing LSD and temporal tracking, and adds less high band to
clean input. Its retained-band cost is not resolved on this panel. With P116
(-3.7/-3.9 dB) and the P115/P114 panels (-2.9 to -3.9 dB), this is the fourth
fresh panel in a row with the same direction.

It is the confirmed experimental candidate. It does not replace P74:
- listening evidence is missing: the [P118 session](cross-source-tail-p118.md)
  was uninformative, because the removed band was not detected even against
  untreated input;
- real-device realtime validation is missing;
- the native `.sxenv` Envelope mode is outside the production ONNX artifact
  contract, so an explicit production-contract migration would be required.

## Evidence

- `data/runs/reserved-panel-p119-20261129/`: reservation, catalog,
  unreserved pool.
- `data/runs/confirmation-p119-20261129/`: registration, panel, cases,
  renders, `records.jsonl` (with absolute missing-band dBFS), `summary.json`,
  `contrasts.json`.
