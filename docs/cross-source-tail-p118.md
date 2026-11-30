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

## 5. Listening session result (2026-11-30): uninformative, not passing

One listener (code Orchi; headphones, quiet room) rated all 20 trials. The
ratings are stored as `ratings/orchi-20261130.json` (SHA-256 `aa095eee685f...`).
`training/scripts/analyze_long_listening_p118.py` decodes them into
`ratings/analysis.json`. No analysis rule was registered with the pack, so
everything below is descriptive.

**Compressed trials (16), mean similarity / naturalness:**

| Condition | Similarity | Naturalness |
| --- | ---: | ---: |
| Hidden reference | 79.9 | 80.8 |
| Untreated | 79.9 | 79.6 |
| P74 parent | 80.5 | 80.0 |
| Bounded envelope | 81.3 | 79.8 |
| 3.5 kHz anchor | 59.1 | 62.5 |

Envelope minus P74 similarity was +0.8 [-3.8, +5.8] over trials (8 wins, 1
tie, 7 losses). The hidden reference ranked first by similarity in only 6 of
20 trials. The anchor was lowest in 16 of 20.

**Why the compressed trials cannot discriminate.** These reasons were
measured after rating, from the pack audio:
- In 9 of 16 trial windows (mostly Vorbis q3 and AAC 96), the codec removed
  under 1 dB of energy above 11 kHz. Reference, untreated, P74 and envelope
  were physically near-identical there.
- In the other 7 (MP3 64, and AAC in one trial), untreated lacked 7-42 dB
  above 11 kHz. The envelope restored much more of it than P74. Energy above
  11 kHz relative to the whole program, in dB:

  | Trial | Reference | Untreated | P74 | Envelope |
  | --- | ---: | ---: | ---: | ---: |
  | 13 | -21 | -46 | -31 | -26 |
  | 16 | -53 | -70 | -60 | -54 |

  Even so, the hidden reference was rated level with untreated (-0.3, 3/1/3,
  a post-hoc subset). The removed band above about 11-13 kHz was not detected
  by this listener, setup and material, so neither restoration could be
  heard to help.
- Trial 9's note that the envelope's "middle part sound level is lower" is
  not supported by measurement. Its 0.5-s levels match untreated and P74
  within 0.1 dB in every band.
- In trial 1 the listener heard the original's own high-frequency noise and
  rated the versions without it as more similar. Some ratings appear to
  express preference or cleanliness rather than similarity to the shown
  reference.

**Clean trials (4).** The envelope scored 86 against 71 for P74 and won all
four, but this is not physically plausible as perception of the processing.
P74 and the envelope differ from the original by -91 to -99 and -115 to -133
dB relative to the program in three trials, and identically (-55 dB, shared
limiting) in the fourth. It is rating noise; trial-to-trial noise for
near-identical stimuli is about 10 points.

**Conclusion.** This session provides no listening evidence for or against
the bounded envelope versus P74 or untreated input. Listening evidence
remains missing; it has not passed. The session does indicate that, for
MP3 64 / AAC 96 / Vorbis q3 at 44.1/48 kHz, the band these codecs remove may
be near or above many listeners' detection, which bounds the perceptual value
of restoring it.

**Next listening design.** Register these before building the next pack:
1. Screen each listener's high-frequency audibility with ABX of reference
   against low-pass versions (16, 14, 12, 10, 8 kHz) on the pack material.
2. Choose trials by a physical criterion fixed in advance, such as a deficit
   above 11 kHz of at least 10 dB in the listened window, and include
   lower-bitrate codecs whose cutoff falls in the audible range.
3. Use paired ABX or forced choice for restoration versus untreated and
   envelope versus P74, and state that similarity means any audible
   difference from the reference, including "cleaner".
4. Use more than one listener.

## 6. What "space" and "detail" correspond to (P120 diagnosis)

**Decoding the session's preferences.** The bounded envelope was the
top-rated stimulus in 9.5 of 20 trials (ties split). The other conditions
were top-rated as follows: original 5, P74 4, untreated 1, anchor 0.5. The
envelope also had the single highest rating (trial 3, Vorbis q3, 90/92).
Positive notes about detail went to P74 (trials 6, 13, 18). Mean differences
remain within rating noise, as above.

`training/scripts/diagnose_stereo_detail_p120.py` measures the 64-s
P115/P114 renders (`data/runs/stereo-detail-p120-20261130/`). The listener's
recurring words "space" and "detail" have physical counterparts that neither
system restores.

**Stereo collapse in the retained treble.** Codecs couple channels above
about 8 kHz:

| Codec | Side/mid vs reference | Coherence (reference 0.76) |
| --- | --- | --- |
| Vorbis q3, 8-17 kHz | -7 to -9 dB | 0.94-0.97 |
| MP3 64, 8-14 kHz | -5 to -8 dB | about 0.93 |
| AAC 96 | near the reference | near the reference |

Below 4 kHz the image is intact. P74 and the envelope leave the retained band
as the codec left it. The envelope's per-channel copy-up gives about the
reference width at 11-17 kHz on MP3. At 17-20 kHz it is too wide (side/mid +3
to +4.5 dB, coherence 0.62-0.69).

**Retained-band holes.** Between 4 kHz and the missing-region start, 13.7% of
untreated time-frequency cells lie more than 10 dB below the reference,
19 dB short on average (MP3 64: 25%, 21.5 dB). P74 leaves 13.5% and the
envelope 13.3%; the envelope's fill acts only above the detector cutoff.

**Directions.**
1. **Stereo restoration:** parametric stereo in the coupled treble. Predict
   the reference side/mid ratio and coherence per band from the collapsed
   input, synthesize the side component with a decorrelator, and give the
   envelope fill a target coherence instead of the copy-up's own.
2. **Detail:** hole filling below the cutoff. The envelope model already
   predicts deficits for every band above 4 kHz; the fill would apply them
   where the codec zeroed cells.

Both need a stereo ruler and hole ruler registered before any candidate.
