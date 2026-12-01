# P84 continuation, crop exposure and transfer

## Question and comparators

[P83](realized-relation-updates-p83.md) found that continuing the original objective lowered fit risk while native transfer MR and high-band spectral-convergence means increased relative to the frozen parents. The four old controls shared two interventions: repeating a tiny interval bank and multiplying the physical Adam step in the final phase readout by 64. P84 crosses those factors. The inference graph uses the original readout coordinates. The target remains the aligned original lossless recording.

| Cell | Training windows | Final readout step |
| --- | --- | --- |
| repeat1 | Original eight P83 draws, eight passes | Canonical |
| repeat64 | Identical to repeat1 | 64 times canonical, P83 old control |
| fresh1 | Eight distinct physical starts per recording | Canonical |
| fresh64 | Identical to fresh1 | 64 times canonical |

Each trajectory starts with its P74 checkpoint and persistent Adam moments. There are two training seeds and two observation models per seed. These four origins share the same continuation schedule and transfer panel. They do not provide four independent samples of music. The unchanged joint objective supervises direct spectra and raw/fused reconstruction. Each arm has 16 updates of four draws with four music and one speech recording per draw and corresponding clean identity roles. This budget isolates the change that P83 observed over 16 steps. It cannot measure convergence.

## Actual exposure and preparation failure

The original preparation stopped before registration, training or scoring. Requiring eight mutually disjoint new full inputs plus the old input exceeded the available source time for speech row `e90c25218b878b82b3e0d89e` (a 4.10 s recording). Several manifest rows cover overlapping physical source times. The failure and source snapshot are in `data/runs/continuation-factorial-p84-20261118/`.

The revised metadata-only schedule keeps every source and the 80:20 draw ratio. Within each slot it matches recording, codec setting, sample rate, channel view, gain and window length. It excludes all original fit inputs including warmup, tracks original source coordinates across manifest rows, and selects a distinct physical start. Among available positions it favors separation up to one full window; the seed breaks ties. Only six speech sources have overlap between new windows. No fresh window overlaps an original window. Historically eligible parent-training material can recur.

| Exposure per trajectory | Repeated | Fresh |
| --- | ---: | ---: |
| Paired / clean identity crops | 320 / 320 | 320 / 320 |
| Recordings, music / speech | 32 / 8 | 32 / 8 |
| Unique MR-supervised seconds | 18.724499 | 143.308556 |
| Unique direct-analysis support, seconds | 18.950095 | 144.924991 |

A separate geometry audit intersected these supervision intervals with the full P74 optimization schedule in physical source time, across codec and channel views. All 18.724499 repeated seconds were covered by P74. Among 143.308556 fresh seconds, 137.539112 seconds overlapped P74 and 5.769444 seconds were previously uncovered. One of 320 fresh slots also matched a P74 row/start/gain exactly. The treatment changes exposure during continuation.

The recording, codec and channel counts match. The treatment combines a different selection of source intervals and greater unique duration. There is one realization of the fresh schedule. Generalizing a coverage effect would require independently sampled schedules. Eligibility excludes reserved catalogs, review sources, and connected file/PCM/work aliases. Transfer uses the same previously exposed 16 music and four speech recordings as P83. Fit scoring always uses the fixed original windows. Raw, proxy and direct scores cover all 40 fit recordings. Native fit covers five of them. Every transfer recording has native output. Channel views are aligned mono.

## Optimizer and control reproduction

All 16 trajectories completed 16 updates. All endpoint and ONNX digests verified, every optimizer step counter advanced by 16, and the saved weights and first/second moments were finite. At each origin, repeat64 reproduced the P83 canonical model, coordinate model and persistent optimizer state bit for bit, and the ONNX bytes matched. Canonical gradient norms ranged from 0.463139 to 8.562546. Four updates exceeded the common clipping norm of five: step 11 of both fresh arms at each seed-13 origin. No repeat arm or seed-12 arm reached clipping. This is an observed exposure-dependent optimizer response. Its causal contribution would need a separate matched intervention.

## Assessment

The [evaluation protocol](../evaluation-protocol.md) applies to the frozen endpoints. The primary population is paired native music transfer. At each origin report fresh minus repeated at each gain, gain 64 minus canonical at each exposure, and their paired difference of differences. The latter is the fresh effect at gain 64 minus the fresh effect at gain 1 in absolute error units. Aggregate cases by recording, then resample recordings 2,000 times with seed 71. These intervals concern the development panel. Contrast signs and interval support are descriptive. The two primary spectral metrics are MR and HF SC. Within-band dynamics, envelope, shape, calibrated absolute errors, coherent fidelity, speech and clean identity remain visible. Untreated input, frozen parent and identity through native DSP each answer a separate question. Historical legacy is outside this comparison.

P84 retains the original per-case metrics and direct component scores. The direct model feature objective uses its existing 256-point analysis. Raw and native scoring use reconstructed audio and the multiresolution protocol. Compare candidate-control directions within each stage. Absolute magnitudes from different rulers are not interchangeable.

## Completed results

All 8,370 case/path records and 192 assessment groups are complete. The 600 fresh native roles produced 240 traced checks, all within existing bounds (maximum PCM discrepancy 2.980232e-7, maximum RMS discrepancy 2.430735e-8). Native rescoring also reproduced 450 verified prior role outputs across repeat64, parents and identity DSP. All original endpoint and graph hashes verified. Thirty-two focused tests passed.

### Fresh versus repeated at the canonical step

Values are percent changes of recording-equal mean errors on the 16 paired music transfer recordings. The brackets give the 95% recording-bootstrap delta interval divided by the observed control mean. Negative values favor fresh exposure. M and P designate each seed's P74 magnitude and phase origins.

| Native ruler | Seed 12 M | Seed 12 P | Seed 13 M | Seed 13 P |
| --- | ---: | ---: | ---: | ---: |
| MR | -0.1500 [-0.412, +0.097] | -0.1379 [-0.382, +0.086] | -0.2059 [-0.530, +0.113] | -0.1518 [-0.398, +0.097] |
| HF SC | -0.0964 [-0.772, +0.399] | -0.1034 [-0.697, +0.326] | -0.0393 [-0.510, +0.408] | -0.0644 [-0.468, +0.296] |
| Within-band spectral dynamics | -0.4036 [-0.714, -0.164] | -0.3379 [-0.602, -0.134] | -0.3988 [-0.626, -0.184] | -0.3661 [-0.592, -0.158] |
| HF PCM RMS | -0.2825 [-0.740, -0.028] | -0.1796 [-0.450, -0.024] | -0.3142 [-0.850, -0.020] | -0.2642 [-0.720, -0.017] |

At gain 64 the corresponding MR changes are -0.1496%, -0.1376%, -0.2048% and -0.1516%, with HF SC changes of -0.0967%, -0.1038%, -0.0392% and -0.0646%. All eight exposure comparisons have unresolved native MR and HF SC intervals. Dynamics and HF PCM have below-zero intervals at both gains and every origin. Canonical-step dynamics improve on 15 or 16 recordings per origin; HF PCM improves on all 16, by 6.24e-6 to 1.09e-5 PCM RMS in the recording-equal mean. Shape and envelope error means increase at all four origins, with intervals spanning zero. Listenability remains unmeasured.

During repeated canonical training, common risk on the original fit music falls versus the parent at every origin (0.23–0.27%), while common risk on transfer music rises (0.20–0.37%). All eight intervals support those directions. Relative to repetition, fresh canonical training gives up 0.21–0.26% on the original fit music, while transfer common-risk means improve 0.35–0.41%. Model-only transfer MR improves 0.35–0.45% at all origins with intervals below zero. Its HF SC intervals span zero before DSP. The native MR effect is smaller after fusion, with intervals spanning zero. These results locate a measurable effect of the crop schedule before DSP and a remaining high-band magnitude problem.

### Step and interaction

At fixed exposure the MR change associated with gain 64 is between -0.00198% and +0.00020%. All eight HF SC step-effect intervals span zero. The native music interaction in absolute HF SC ranges from -2.08e-6 to +6.67e-7, with intervals crossing zero throughout. One of four MR interaction intervals is above zero (seed 13 magnitude, +2.80e-6, interval +2.0e-8 to +6.47e-6). Some small shape effects are resolvable. None establishes an audible effect or a general step-by-exposure interaction. The exposure contrast explains more of the observed music response on this panel.

### Fidelity, strata and counterexamples

- Relative to its frozen parent, fresh1 still increases native music HF SC by 0.077–0.158% across origins. One interval is wholly adverse. Relative to untreated input, HF SC rises 27.68–28.28% with broad intervals spanning zero; HF PCM rises 3.20–3.37% with all intervals above zero. Relative to identity DSP, MR falls 5.57–6.06% and HF SC falls 3.87–4.32%, all intervals below zero. These comparator differences prevent a restoration or deployment qualification.
- On four paired speech transfer recordings, fresh1 versus repeat1 increases MR 0.21–0.31% and HF SC 0.41–0.55%; three MR and two HF SC intervals are above zero. Speech dynamics and HF PCM improve at every origin. Clean speech native output scores match across cells. Clean music has mixed individual changes with four unchanged recordings. The per-recording absolute and relative errors remain in the assessment.
- At both gains and all four origins, the largest adverse music HF SC exposure change is case `0/3`, source prefix `9dcc08a48d4b`, with absolute SC increments 0.009987–0.013024. Its calibrated reference HF RMS is 9.45e-6. At seed 12 magnitude, the canonical HF PCM error falls from 1.02846e-5 to 1.01188e-5 while HF SC increases. Tiny absolute signal and opposite rulers do not determine audibility.
- On the canonical-step panel, the three MP3 CBR 320 recordings have mean HF SC increases of 0.67–1.27% across origins, and the three Vorbis VBR q3 recordings have decreases of 1.11–1.86%. Each source has a single selected transfer draw here, so codec and recording are confounded. Retain these examples in the full panel.

### Decision

Prioritize the source-time schedule in the next matched training study. Keep the canonical step as a fixed control. This experiment supplies evidence for learning dynamics that transfers beyond the repeated bank. It leaves the main native magnitude benefit unresolved and provides no basis to change default weights. Before funding a broader training run, freeze multiple independently drawn training schedules and longer music excerpts from reserved works; exclude those works across file, decoded PCM and aliases. Set the equal budget using a target for unique supervision and a training-only convergence rationale. Keep all endpoints, retain the original-reference music and speech objectives, and test improvements against the frozen parent and untreated input. The next spectral question is whether a benefit on raw MR and dynamics reaches native HF magnitude and envelope across recordings and codecs.

## Listening and reproducibility

The P74 long-form listening pack was checked separately. All 203 pack files matched its completion receipt. Its 20 trials contain 200 finite, ten-second stereo WAVs at 48 kHz, including the shown references. The local form records reference similarity, high-frequency naturalness and observations. Open `data/runs/phase-temporal-training-p74-20261110/longform-recheck/listening/index.html` and export ratings before accessing the private mapping. This pack compares historical P74 conditions. Human ratings are pending and P84 endpoints are outside the pack.

The runner is [run_continuation_factorial.py](../../training/scripts/run_continuation_factorial.py). The revised execution, immutable schedules, snapshots and raw evidence live under `data/runs/continuation-factorial-p84-20261118-v2/`. The corresponding focused tests cover the source schedule, interaction, step equivalence, P83 update/scoring, source-time isolation and strict protocol-v2 aggregation. Render timings in this diagnostic do not qualify callback availability, physical devices, or release weights.

The separate [review command](../../training/scripts/summarize_continuation_factorial.py) verifies the main completion receipt and exports `comparisons.csv` (29,040 rows) and `music-codecs.csv` (2,880 rows) to `data/runs/continuation-factorial-p84-review-20261118/`. It includes effect sizes, directions, recording counts, undefined counts and intervals. The complete run retains every metric and counterexample. The repository CLI additionally protects existing attempts from duplicate launches. The frozen source in the run identifies the actual executable version.
