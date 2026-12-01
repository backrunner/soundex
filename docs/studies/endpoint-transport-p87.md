# P87 high-frequency reconstruction at the frozen continuation endpoints

## Question and comparisons

[P86](spectral-attribution-p86.md) observed eight positive mean high-frequency power responses at magnitude crossover followed by eight negative responses after phase crossover and synthesis. Those were first optimizer steps evaluated on short mono channel views. [P85](schedule-replication-p85.md) measured spectral regression after 32 steps on twelve reserved stereo works. The two studies used different recordings. P87 evaluates both time points and both frozen P74 magnitude parents on the same material. It uses previously exported weights and takes zero optimizer steps.

The prospective mechanism comparison is the change in predicted HF power relative to each endpoint's own parent. The P86 pattern is a positive recording mean at magnitude crossover and a negative mean after phase crossover. Each stage has its own paired interval. The difference between stage responses is also paired within recording before bootstrapping. At each time point a second contrast compares fresh exposure with repetition at the same schedule and seed. The eight trajectories share the same panel. They do not constitute eight independent samples of music.

## Sources and exposure

Both complete P85 schedules contribute 2,560 paired crop slots across their fresh and repeated banks and 125 unique source recordings. Exclusion uses the transitive closure of original file hashes, decoded PCM hashes and work aliases across the processed manifests, local library catalogs and registered evaluation catalogs. The P74 development review, P84 transfer and P86 transfer sources are also protected. Of 81 eligible TRAIN music recordings, 77 had reviewed stereo originals meeting the fixed support requirements. Selection favored the least represented genre, then artist, then a seeded hash. Each choice excluded its connected work aliases. All 18 selections had documented source grants, hash-checked evidence and verified lossless masters. Their run-local evaluation catalog reserves them for future training and calibration.

The 18 works cover ten catalog genre labels and 14 named authors. Region labels include North America (8), Japan (3), China (2), Korea (2), Europe (2) and unknown (1). Fifteen selected file hashes occur in the historical P74 optimization draws. The panel measures transfer across recordings disjoint from the 32-step continuation. Earlier training exposure precludes an independent-test claim.

The first preparation attempt stopped before reserving audio, rendering or scoring. Some historical manifest rows store the reviewed artist identifier inside the source review or supply a credited author instead of a top-level artist ID. The corrected selector reads those existing fields and uses an explicit unknown label if necessary. Its deterministic source ranking uses metadata only. The failure is retained in `data/runs/endpoint-transport-p87-20261118/prepare-failure.json`.

## Matched audio and stages

Each original contributes one simultaneous stereo excerpt. Alternating source indices use 25% or 65% of the available source span and 44.1 or 48 kHz respectively. MP3 CBR 64, AAC-LC CBR 96, Vorbis q3 and clean identity cover every work. The encodes include a guard on both sides of the scored region. Each compressed role and its clean counterpart share the exact original stereo reference. The whole-file hashes, decoded hashes, codec alignments and per-channel residual offsets are checked before scoring. The native renderer begins with 88 real input hops preceding the common source score start. The 128-sample OLA delay is applied only to output alignment.

| Measurement | Cases per model | Support |
| --- | ---: | --- |
| Native final output | 54 compressed and 18 clean | Ten seconds per source, 180 distinct source seconds |
| Six consecutive Rust stages | 18 MP3 and 18 clean | 512 streamed hops, scored output hops 89 through 510 inclusive |
| Independent per-frame magnitude and overlap | Same 36 cases | Exact frame data for the four linear synthesis stages |
| Output controls | Same excerpts as their corresponding comparisons | Untreated input, identity through DSP, legacy, and each frozen parent |

Every graph uses the project Rust frontend, ONNX CPU inference and actual DSP. The short trace and the ten-second normal replay start at the same source sample with the same model history. Every traced output sample must match the corresponding normal prefix bit for bit. The six ordered observations are raw OLA, activity/bypass, magnitude crossover, phase crossover, wet limiting and final output. The first four are Rust shadow synthesizers observing the actual intermediate frame values. Ordered responses do not define independent causal shares.

The strict [protocol-v2 metrics](../evaluation-protocol.md) cover MR, HF spectral convergence, gain-independent shape, envelopes, signed spectral dynamics, calibrated errors, stereo mid/side and coherent fidelity. A separate FFT1024, hop256 ruler measures positive HF magnitude increments against the original stereo reference, with both relative error and absolute bin-change RMS retained. An absent reference gives an undefined relative measure. Each recording contributes equal weight. Within each recording, the long compressed aggregate gives equal weight to its three codecs. The 95% percentile intervals use 2,000 paired recording resamples with seed 71. Sizes of changes, uncertainty due to recordings and audibility have separate interpretations.

### Adjacent-frame interference

With a periodic Hann of size 256 and hop 128, each scored sample has two synthesis contributions. For the >=8 kHz input-frame bins alone, let the normalized tail of the preceding frame be `u` and the head of the current frame be `v`. The mean reconstructed power is exactly `mean(u² + v²) + 2 mean(u v)`. The first term measures individual contributions and the signed cross term measures their overlap. Each component is also measured on clean reference frames. Equal magnitudes can produce constructive or destructive overlap. The HF-input component has energy in sample space after synthesis and windowing. Its power differs from the independent output-band STFT ruler used for the primary comparison.

P87 checks this identity and reconstructs each full-spectrum shadow stage from its actual Rust magnitude/phase fields. The pre-existing P67 PCM correspondence bounds are a maximum sample error of 2⁻¹⁴ and RMS error of 2e-5. Tests cover aligned clean stereo tones, weak and silent references, opposite phase on alternating frames, shifted attacks, source aliases and historical artist metadata. One analytic test originally used an absolute-only tolerance of 1e-28 when comparing approximately 0.02 with the closed-form sine power. A 4.5e-17 floating-point difference exposed that test error. The corrected synthetic test uses relative tolerance 1e-12 with an absolute tolerance at zero, independently of any candidate score.

### Fixed-graph fusion control

[P37](fusion-boundary-audit.md) evaluated inference-time fusion variants on an earlier architecture. P87 adds the existing Rust `magnitude-only` diagnostic on the two P74 parents and all eight 32-step endpoints for every ten-second MP3 and clean case. It keeps the learned magnitude and existing magnitude crossover. On active frames it uses the model's phase directly. Detection, bypass, limiting, gating and the rest of the deployment path still execute. The logged Rust mode must agree with the registered mode. The supplement was registered during the main replay before reviewing candidate scores. It measures within-graph quality and the difference in endpoint-minus-parent response between the two phase policies.

## The P86 sign reversal does not transfer consistently

On the 18 stereo MP3 prefixes, **zero of eight first steps** and **one of eight 32-step endpoints** raised mean HF power at magnitude crossover and lowered it at phase crossover relative to their own parent. P86 observed eight of eight first steps on its ten short mono channel views with mixed codec settings. This comparison changes the recording, excerpt, channel treatment and codec mix together. It establishes panel dependence without isolating which difference caused it. Clean stereo prefixes had zero of eight reversals at either time point.

| Schedule / exposure / parent | Step 1 magnitude → phase | Step 32 magnitude → phase | Step 32 individual works crossing / 18 |
| --- | ---: | ---: | ---: |
| 851 / fresh / 12 | −0.010 → −0.040 | −0.867 → −2.424 | 1 |
| 851 / fresh / 13 | −0.057 → −0.135 | −0.915 → −2.279 | 2 |
| 851 / repeat / 12 | +0.016 → +0.032 | −0.389 → −1.032 | 1 |
| 851 / repeat / 13 | −0.012 → −0.016 | −0.928 → −1.886 | 1 |
| 852 / fresh / 12 | −0.007 → −0.026 | +0.040 → −0.060 | 1 |
| 852 / fresh / 13 | −0.014 → −0.025 | +0.173 → +0.319 | 0 |
| 852 / repeat / 12 | −0.041 → −0.089 | +1.392 → +2.829 | 0 |
| 852 / repeat / 13 | −0.063 → −0.128 | +1.187 → +2.625 | 0 |

Values are endpoint-minus-parent changes in output-band power as percentages of the same parent's mean final native power on these prefixes. For the sole crossing cell, the magnitude response was +0.040% [−0.076, +0.145] and the phase response was −0.060% [−0.332, +0.111]. Both intervals include zero. The paired phase-minus-magnitude change was −0.100% [−0.271, −0.003]. Only work `b7437fc02e0b` individually crossed in that cell. Seventeen of eighteen leave-one-recording-out panel means retained the crossing. Omitting `7758253dc439` put both means above zero.

Schedule 851 already reduced raw power in all four endpoints. Schedule 852 increased it in all four. The phase stage magnified either direction in several cells. Its paired change from magnitude crossover had five negative and three positive intervals at step 32. In the four fresh-minus-repeat comparisons, MP3 phase-stage power was lower in every cell. On the matching short raw OLA, HF spectral convergence error was already 0.116–0.806% higher than the frozen parents for all eight endpoints. Five paired intervals excluded zero. The 8–12 kHz sub-band also had eight increases at raw OLA. A final-stage change alone cannot account for those upstream errors.

The per-frame magnitude input is identical across magnitude and phase crossover. Across step-32 cells the difference in mean frame power response was at most 2e-20 PCM² in magnitude. After windowing, both individual half-frame power and the overlap product changed in the same direction within each cell. For 851 fresh/12, the corresponding changes were −2.14e-6 and −5.27e-7 PCM². For 852 repeat/12 they were +1.97e-6 and +5.01e-7 PCM². Adjacent-frame cancellation alone cannot explain this pattern. Redistribution within each synthesis window also affects the output.

## Ten-second reconstruction against original lossless music

| Contrast on three equally weighted codecs | MR error | HF spectral convergence error | HF magnitude error, PCM RMS | Coherent HF waveform error, PCM RMS |
| --- | ---: | ---: | ---: | ---: |
| Eight endpoints versus their own frozen parent | −0.163% to +0.196% | +0.140% to +0.318% | −0.099% to +0.613% | −0.471% to +0.343% |
| Four fresh versus matched repeat | −0.273% to −0.003% | −0.100% to +0.160% | +0.150% to +0.376% | −0.458% to −0.080% |
| Eight endpoints versus untreated compression | −5.133% to −4.519% | −4.586% to −4.131% | −6.291% to −5.123% | +1.396% to +2.534% |
| Eight endpoints versus historical legacy | −3.326% to −2.700% | −3.511% to −3.051% | −2.275% to −1.056% | −0.247% to +0.872% |
| Eight endpoints versus identity through actual DSP | −5.145% to −4.531% | −4.543% to −4.088% | −6.186% to −5.017% | +1.407% to +2.544% |

Each range spans the cell means relative to its stated control. All eight endpoints worsened gain-independent HF shape (+0.600% to +1.458%). Five HF convergence intervals and six shape intervals excluded zero in the adverse direction. All eight MR intervals spanned zero. Mid-channel HF convergence increased in all eight means. Side-channel changes ranged from −0.971% to +0.767%, and sub-8-kHz waveform-error changes ranged from −0.000135% to +0.000064%. Relative positive-attack errors ranged from −0.185% to +0.254% and within-band spectral-dynamics errors ranged from −0.356% to +0.354%.

Fresh exposure reduced mean coherent HF error, HF prediction power and positive-attack error in all four matched comparisons, with four intervals below zero for each metric. Absolute HF magnitude error increased in all four and three intervals excluded zero. P85's four adverse MR intervals on twelve reserved recordings do not replicate on P87. Here the four fresh MR means decrease, with all intervals spanning zero. The fresh endpoints had higher HF convergence error than their parents in every MP3 and AAC cell, with all eight codec-specific intervals above zero. Vorbis varied by cell. Both parents underpredicted final HF power on 17/18 recordings after averaging the three codecs. In the two 852 repeat cells every one of these 17 recordings moved closer in total power while aggregate HF shape error still rose. Power calibration and spectral shape need separate supervision and assessment.

The weakest HF reference, `3191d8517657`, had 4.195e-5 PCM RMS (−87.55 dBFS). It also had the largest adverse individual HF convergence change. At 852 repeat/13 its error rose from 0.61082 to 0.62771 while calibrated magnitude error rose from 2.5621e-5 to 2.6330e-5 PCM RMS. The largest absolute magnitude-error increase was on `7758253dc439`, a much stronger reference at 0.07755 PCM RMS. At 851 fresh/12 the corresponding error rose from 0.046071 to 0.046555 PCM RMS. These rankings describe different consequences. Every recording is retained in the machine-readable results.

## What changing the phase policy buys

The same ten fixed graphs, including both parents, improved ten-second MP3 MR by 0.769–0.791% and HF convergence by 0.628–0.682% when they used model phase directly on active frames. All ten recording intervals favored this intervention for each spectral metric. Simultaneously, coherent HF waveform error rose 0.494–0.823% and sub-8-kHz waveform error rose 0.701–1.249%, with all ten intervals above zero for both. On clean audio, MR rose 0.477–2.061% and HF convergence rose 0.913–2.495%, again with all ten intervals above zero. Clean parent errors are small in absolute terms. For seed 12 under current DSP, mean clean HF magnitude error was 5.43e-5 PCM RMS and coherent HF error was 7.19e-5 PCM RMS.

The endpoint-minus-parent **interaction** from switching phase policy ranged from +0.002 to +0.019 percentage points of the current parent's MP3 MR and from −0.013 to +0.026 points of its HF convergence. Only one of the eight intervals excluded zero for each metric. With both endpoint and parent using direct phase, all eight endpoint HF convergence means still regressed (+0.080–0.551%, six adverse intervals). The MP3 spectral benefit of the switch is shared by the parents and endpoints. The clean and coherent costs rule out using this diagnostic as a general fix for the continuation.

## Splitting magnitude error into band level and frequency distribution

This exploratory analysis followed inspection of the registered results. For each physical channel, frame and frequency band, let `a` and `b` be the predicted and reference vectors of calibrated nonnegative bin magnitudes. Their squared error is the sum of two nonnegative terms:

```text
||a − b||² = (||a|| − ||b||)² + 2 (||a|| ||b|| − a·b)
```

The first term measures a mismatch in the frame's overall band level. The second measures how its energy is distributed across frequency, weighted by the two observed band levels. It is zero when either band is silent. An entirely missing nonzero reference is charged to the level term. The separately reported gain-independent shape ruler also retains its missing-prediction convention. These definitions answer different questions.

P87 recovered these terms from the saved magnitude and envelope RMS values by squaring **at each FFT size before averaging**. A separate per-bin computation on the first MP3 parent output reproduced the spectral-distribution term to 2.12e-21 PCM² across all 12 band/resolution combinations. No target-assisted gain or phase was applied to audio.

Across the three codecs and ten-second final outputs, the above-8-kHz spectral-distribution term increased at all eight endpoints by 0.133–1.096% of their parent's **total HF squared magnitude error**. Two intervals excluded zero. The level term ranged from −0.485% to +0.531% on the same scale. The distribution term also rose in all eight raw MP3 means on the short prefixes (+0.115% to +0.483%, two intervals above zero). The level term there ranged from −1.264% to +1.083%. For the narrower 8–12 kHz interval, six long-form aggregate distribution means increased. Above 16 kHz, seven decreased while all eight level-error means increased. These results favor testing the distribution of energy across the HF spectrum. They do not justify a blanket treble boost or a penalty tuned to one sub-band.

## Decision and evidence

The fixed 32-step continuations retain spectral improvements over untreated and historical controls. They provide no consistent improvement over their frozen parents on the two primary rulers. The failure to reproduce P86's sign reversal on this stereo MP3 panel, the upstream increase in HF shape error, and the shared clean/coherent costs of direct phase leave neither a global phase-policy change nor longer training under the same objective supported.

The next matched TRAIN experiment should perturb one factor: add original-reference supervision for the distribution of HF magnitude across bins to the **raw reconstructed output**, while retaining the same direct spectral loss, clean-identity weight and deployed DSP. Keep the current objective as the trained control. Before scoring, fix the weight or fit-only weight-calibration rule, input mixture, two schedules, both parent states, full equal step budgets and endpoint hashes. Check reference equality, missing prediction, silent and weak bands, finite differences and raw-to-native correspondence before training. Compare both amplitude terms, HF convergence and shape, positive attacks, coherent error, clean preservation and stereo against the paired originals. Use newly reserved source-disjoint music for selection-independent evaluation. P85 and P87 now serve as rechecks. A proposed term still needs evidence of training benefit, blind listening and separate real-time qualification.

P87 evaluated 1,440 normal stereo outputs and 720 ordered Rust traces. All 720 short prefixes matched the corresponding normal output sample for sample. Across 2,880 independently reconstructed shadow stages, worst peak and RMS discrepancies were 4.24e-7 and 3.88e-8 PCM. The primary run retained 8,748 case/stage score rows and 66,152 aggregate CSV rows. Every CSV row had all 18 recordings defined. Thirty-two paired means and intervals were independently reconstructed from per-case scores. All 360 additional phase-policy outputs reported the intended runtime mode. The full local Python training test suite passed 1,021 tests with 269 warnings. The study includes music at two sample rates, three compressed settings and clean stereo. Speech transfer, human preference, physical-device listening and runtime qualification remain open.

Local evidence is stored in the following directories:

- `data/runs/endpoint-transport-p87-20261118-v2/` contains the frozen registrations, evaluation catalog, 72 cases, renders and paired bootstraps. `assessment/comparisons.csv` contains the direct contrasts. `assessment/phase-minus-magnitude/` contains the paired stage interactions.
- `data/runs/endpoint-transport-p87-fusion-20261118/` contains the registered direct-phase experiment. Its `assessment/` records within-graph, endpoint-minus-parent and phase-policy interaction contrasts for both input roles.
- `data/runs/endpoint-transport-p87-report-20261118/` contains the independent source and score audits, recording-level counterexamples, error decomposition, executable post-hoc analysis and interval figure. The registered analysis entry points are `training/scripts/run_endpoint_transport.py` and `training/scripts/compare_endpoint_phase_fusion.py`.
