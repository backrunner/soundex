# P118 cross-source tail of the envelope error, and a current listening pack

P115-P117 left the bounded envelope configuration about 3-4 dB ahead of the
native P74 parent, but every model is 2-3 dB worse on source-disjoint panels
than on TRAIN-side validation. P118 diagnoses that gap without training and
builds a blinded listening pack for the current configuration. No candidate,
threshold or improvement claim follows. All panel material used here (P115,
P114) is already exposed.

## 1. Long context fits training sources (closes P117)

`training/scripts/diagnose_carried_p117.py` scores the frozen P117 and P115-A
endpoints in the training feature domain. The ruler is missing-band window
error (16-frame Hann^2 windows; bands with median input/reference ratio below
-10 dB), degraded input. Carried-state model, seed 1 / seed 2:

| Set (low-bitrate codecs) | Streaming | Bounded | Effect of history |
| --- | --- | --- | --- |
| TRAIN works | 6.61 / 6.57 | 7.44 / 7.64 | -0.8 / -1.1 dB |
| Held-out validation works | 6.75 / 6.89 | 6.95 / 7.05 | -0.2 dB |
| P115 panel | 11.93 / 10.61 | 9.28 / 8.76 | +2.6 / +1.9 dB |
| P114 panel | 9.76 / 10.17 | 9.26 / 9.71 | +0.5 dB |

The benefit of history shrinks with distance from the training sources and
reverses on new sources, which points to source-specific context fitting.
The missing-band ruler on validation ranks carried streaming 0.2-0.55 dB
behind restart bounded: the right direction, but much weaker than the panels.
For every model, bounded error is about 6.0-6.6 dB on validation and
8.2-9.7 dB on the panels. Validation drawn from the training sources
understates cross-source error.

## 2. The gap is a tail, of two kinds

`training/scripts/diagnose_panel_tail_p118.py` relates the recording-level
ERB RMS of the P115-A seed-1 bounded renders to calibrated PCM levels. The
P107 calibration gives mean square, in dBFS.

Medians are only 1-2 dB above validation, at 7.0-8.2 dB against 6.1. The 90th
percentiles are about 13 against 8. ERB RMS is uncorrelated with the
reference's absolute missing-band level (r = 0.07). The tail mixes two cases:

- **Audible under-fill of bright material.** In these the missing band is
  only 17-25 dB below the whole spectrum:

  | Recording | Reference | Render |
  | --- | ---: | ---: |
  | Gamardah Fungus, ambient | -40 dBFS | -71 dBFS |
  | jlowery, electronic | -40 dBFS | -53 dBFS |
  | Daniel Birch & Ben Pegley | -35 dBFS | -45 dBFS |

- **Weak bands.** Here the relative errors are large but the absolute levels
  are low: The Ghost of an Alien and Double Happiness have references at
  -82/-83 dBFS, and Meho and Mealine Sessions about -70 dBFS. Large relative
  scores do not establish audible severity here.

## 3. The edge continuation is not predictable from the local spectrum

`training/scripts/diagnose_edge_step_p118.py` measures the reference's edge
step: band power density in the first two missing half-ERB bands minus the
last two retained ones.

| Population | Edge step, median (10th / 90th pct) | Bias change per dB of edge step | r |
| --- | --- | --- | ---: |
| TRAIN (192 sequences, low codecs) | -2.7 (-6.7 / -0.7) | -0.20 | -0.25 |
| P115 panel | -2.1 (-5.3 / +1.5) | -1.29 | -0.79 |
| P114 panel | -3.2 (-5.1 / -1.6) | -1.08 | -0.45 |

The edge distributions are similar, but the model tracks about 80% of the
edge on training sources and none of it on new sources. It falls back to an
average edge, so bright recordings are under-filled about 1:1.

The observable cue, the input's density slope over the last retained bands,
is weak:

| Population | Correlation with edge step | Residual SD with a TRAIN-fitted map |
| --- | ---: | --- |
| TRAIN | 0.32 | 3.8 to 3.6 dB |
| P115 panel | 0.50 | 5.0 to 4.3 dB |
| P114 panel | 0.23 | 2.8 to 2.8 dB |

**Implication.** How far the high band continues past the cutoff is mostly
not inferable from the current frame's local spectrum. Edge tracking on
training sources reflects source-specific fitting, the same mechanism that
made P117's long context fail. A slope-extrapolation or cutoff-aligned
parameterization is therefore not supported by this evidence.

The remaining error is roughly:
- 4-5 dB of per-recording edge uncertainty;
- the ~5 dB fill/render floor found in P114;
- an estimated 1-2 dB of headroom for envelope-model changes.

More distinct sources (genre breadth, not more electronic from four authors)
remain the plausible lever for transferable cues.

## 4. Current listening pack

`training/scripts/build_long_listening_p118.py` writes
`data/runs/long-listening-p118-20261129/listening/` (local, 20 trials). It
supersedes the unrated P111 pack, whose candidate is no longer leading. The
plan was frozen before any audio:
- 16 compressed trials (seeded work order across the 40 P115/P114 works,
  codecs cycling) and 4 clean-input trials;
- a fixed 10-s window from seconds-20 to seconds-10 of each 64-s excerpt;
- conditions: untreated (compressed trials only), native P74 parent, P115-A
  seed 1 bounded (preferred P115 arm, lowest registered seed), hidden
  reference and a 3.5 kHz anchor.

Below 3 kHz every processed condition correlates 0.954 or better with the
reference, consistent with alignment at codec fidelity. The key is in
`listening-key.json`, outside the listener folder. Ratings are pending.

## Evidence

- `data/runs/carried-diagnosis-p117-20261129/`
- `data/runs/panel-tail-p118-20261129/`
- `data/runs/edge-step-p118-20261129/`
- `data/runs/long-listening-p118-20261129/`
