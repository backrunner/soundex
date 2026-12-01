# P88 matched training with raw high-frequency magnitude shape supervision

## Question and fixed controls

[P87](endpoint-transport-p87.md) found higher mean high-frequency convergence and shape errors at all eight P85 continuation endpoints than at their frozen parents. Errors were already present in raw overlap-add (OLA) before deployment fusion. The estimated distribution component of full-band HF magnitude error also rose in every endpoint mean. [P9](shape-coordinate-study.md) changed decoder coordinates and [P32](spectrum-priority-study.md) compared raw multiresolution spectral supervision. P88 tests an additional reference-weighted frequency-distribution loss on the raw reconstructed waveform of the paired compressed training inputs. Its comparison uses the full original joint objective as a matched trained control.

Both P74 magnitude parents had completed 16,384 updates. P88 starts every arm with its parent's parameters and Adam moments. It uses the two complete fresh-exposure schedules from [P85](schedule-replication-p85.md). At each schedule/parent combination the treatment and control receive exactly the same 32 steps at the inherited canonical step size, four batches per step, four music recordings and one speech recording per batch. Every paired crop has a clean counterpart. The control uses the original direct, raw and fused reconstruction losses. Treatment adds one term to the paired half. The clean role keeps its original weight. This budget tests a change at the step count where the regression was measured. It cannot establish convergence.

| Fit exposure per trajectory | Schedule 851 | Schedule 852 |
| --- | ---: | ---: |
| Paired crops, plus the same number of clean inputs | 640 | 640 |
| Music / speech crop slots | 512 / 128 | 512 / 128 |
| Unique music / speech recordings | 64 / 16 | 64 / 16 |
| Unique supervised waveform seconds after warmup and overlap | 272.266 | 274.496 |
| Unique direct frame-analysis support, seconds | 275.331 | 277.605 |

The schedules share 35 recordings. A separate audit verified the hashes of all 1,212 clean and compressed files used from 606 processed manifest rows. P85 retains the per-slot codecs, rates, physical channel views, gains and source-time coordinates. The confirmatory comparisons use fresh evaluation recordings sampled once for all endpoints.

## Loss and frontend correspondence

At FFT sizes 256, 1024 and 2048, P88 measures one-sided Hann-calibrated magnitudes at bins at or above 8 kHz, with hop size one quarter of each FFT. Each frame's predicted and original magnitude vectors receive one additional common coordinate equal to the square root of a reference-dependent floor. The floor is 1e-4 of the clean example's mean full-band power at that resolution plus 1e-12 PCM². Normalize both augmented vectors to unit length and take half their squared Euclidean distance. Weight each frame by its clean HF power and divide by the mean clean HF power plus the floor. Average over the three FFT sizes and paired examples. The canonical objective receives half of **0.25** times this auxiliary. The coefficient was fixed without seeing the evaluation scores. The auxiliary is approximately gain-independent for energetic frames. Below the floor it also responds to magnitude.

All FFT windows lie inside the supervised raw OLA waveform. The model uses detached 80-hop history. The waveform supervision starts at output hop 89 and omits the final hop. Loss support adds no runtime lookahead. For identical audio the loss and gradient are zero. The auxiliary disregards a silent target and gives a positive penalty for a missing energetic prediction. At exactly zero predicted PCM, the PyTorch complex magnitude has a zero subgradient. The existing direct and reconstruction losses remain important. Analytic tests cover both rates, same-energy frequency swaps, gain changes, silent inputs and directional finite differences at ordinary and weak levels.

The first registered preflight failed **before any optimizer step**. With both parents, the first paired 851 input exceeded the existing P67 peak/RMS correspondence limits of 2⁻¹⁴ and 2e-5 PCM. The worst peak and RMS were 2.00e-4 and 2.75e-5. The same Rust predictions synthesized in PyTorch agreed with the Rust raw stage. A full factorial replay swapped the physical input spectra, causal context and detector condition one at a time on all eight original checks. On the two failed cases, replacing the spectra alone reduced waveform RMS disagreement to 3.0e-8 or below. [P25](context-deployment-audit.md) also documents differences between the historical training frontend and physical inference.

The revised registration gives only the additive branch the actual Rust input magnitude/phase features for each paired fit crop. It uses the original context, input-only condition, original targets, state convention and weight. The existing three losses still take the historical training path. An identity graph extracts the Rust input features from the paired PCM. Features on all original preflight cases were bitwise identical to those observed using the corresponding parent graphs. Passing the corrected branch on the same eight paired/clean checks gave worst peak 2.09e-7, RMS 3.05e-8 and absolute shape-risk difference 8.20e-8 versus the native raw stage. The original bounds, examples, source reservation and 64 prepared evaluation pairs carried forward into the revision.

## Prospective panel and interpretation

The selection pool comprised 56 approved stereo masters. The study reserved 16 distinct works before training, balancing genre then credited author and breaking ties by a seeded hash. Across 41 local metadata inventories, a separate connected-component audit found no file, decoded PCM or known work alias shared with the historical run catalogs or manifests. The pool yielded four ambient, four electronic, four rock and four genre-unlabeled works, with ten credited author labels. Geographic coverage is undocumented for this panel. Artist independence, commercial-catalog representativeness and generalization to speech require separate evidence.

Each source contributes one simultaneous stereo excerpt at 44.1 or 48 kHz. The evaluated ten seconds are identical for MP3 CBR 64, AAC-LC CBR 96, Vorbis q3 and a clean-input control. There are 160 unique source seconds. All 128 per-channel alignment checks measured zero residual samples. The Rust replay has 88 hops of real input history before the common source score start and a 128-sample synthesis delay. The MP3 and clean roles also have 512-hop native traces with short raw, intermediate and final outputs. All comparisons use the original uncompensated lossless PCM as the reference, including any reference peaks affected by output limiting.

The [protocol-v2](../evaluation-protocol.md) primary measures are native multiresolution error (MR) and HF spectral convergence (SC). Each recording contributes equally and the three codecs have equal weight within a recording. All intervals are 95% percentile intervals from 2,000 paired recording resamples with seed 71. The registered primary comparison is shape treatment versus its schedule- and parent-matched trained control in all four cells. Frozen parents, untreated compression, historical legacy and identity through Rust DSP are separate comparisons. HF distribution, level and total squared error use the exact P87 decomposition at each resolution. Shape, attack, signed within-band dynamics, low-frequency preservation, stereo and coherent HF PCM remain visible. The four cells reuse the panel. Their intervals have no multiplicity adjustment.

An additional four-utterance speech replay and a blinded listening allocation were fixed before any scoring. The speech excerpts are the exposed P85 diagnostics for a single VCTK speaker, p340. The listening set uses one trial per music work and crosses the four model comparisons with the three codecs and clean input once. Conditions are the untreated input, frozen parent, matched control, shape candidate, hidden reference and 3.5 kHz anchor, with one common playback gain per trial. Human ratings require a listener.

## Training checks

All eight trajectories completed 32 updates, for 256 optimizer steps in total. For each of the four matched controls, the final parameters, Adam state, 32-step history and exported ONNX graph reproduced P85's fresh continuation exactly. All eight trajectories had nonzero parameter displacement at every step. The treatment-control parameter-distance norms ranged from 0.000909 to 0.002427, with 206,552–206,706 floating-point entries differing per endpoint.

At the parent on the first complete update, the added gradient norm was 0.375–0.740% of the canonical gradient norm on schedule 851 and 2.465–5.329% on 852. Their cosines were −0.243 and +0.002 on 851, −0.853 and −0.727 on 852. The same fixed coefficient therefore produced different contributions across the two sets of fit recordings. Adam state and gradient clipping also affect the actual parameter update.

The first and last update's four fit batches were rescored at the frozen endpoints under both objectives. Against its trained control, the treatment reduced the exact paired shape risk in all eight schedule/parent/batch comparisons, by 0.022–0.499%. Six common-objective comparisons decreased. On the final 852 batch group the common objective increased 0.0363% and 0.0188% while the shape risk fell 0.419% and 0.499%. These are matched fit measurements on sampled training audio.

The one-speaker recheck found 0.028–0.054% lower MR and 0.052–0.091% lower HF SC than the trained controls on compressed speech. All four HF waveform-error means increased, by 0.019–0.038%. All four clean utterances had zero MR and HF waveform error in the compared outputs. The registered clean relative changes against a zero error baseline have no percentage interpretation. The four control replays independently reproduced the corresponding stored P85 speech scores for every metric and role. Intervals from four utterances of the same person cannot establish between-speaker generalization.

## Native stereo results on previously unexposed works

All changes below are relative to the trained control at the same schedule and starting checkpoint. Negative changes in error favor the treatment. The ranges in brackets are paired recording-bootstrap intervals, expressed as a percentage of the observed control mean. The four cells share the same works.

| Schedule / parent seed | MR change, % [95% interval] | HF SC change, % [95% interval] | HF shape change, % [95% interval] | HF waveform RMS error change, % |
| --- | ---: | ---: | ---: | ---: |
| 851 / 12 | −0.0143 [−0.0262, −0.0023] | −0.0090 [−0.0175, +0.0004] | −0.0486 [−0.0831, −0.0240] | +0.0076 |
| 851 / 13 | −0.0156 [−0.0290, −0.0033] | −0.0138 [−0.0231, −0.0055] | −0.0486 [−0.0816, −0.0264] | +0.0114 |
| 852 / 12 | −0.0540 [−0.1141, +0.0101] | +0.0534 [−0.0936, +0.3044] | −0.1038 [−0.1897, −0.0020] | +0.0746 |
| 852 / 13 | −0.0560 [−0.1083, −0.0061] | −0.0208 [−0.1022, +0.0929] | −0.1130 [−0.1949, −0.0283] | +0.0885 |

**The added loss transfers on its own target.** On ten-second native compressed audio, the exact auxiliary declined 0.039–0.290% across the four cells. All four intervals were below zero. The independently defined evaluation shape error and calibrated HF magnitude RMS error also declined in all four, with all eight intervals below zero. Magnitude RMS changes were −0.0125% to −0.0680%, or reductions of 9.66e-7 to 5.25e-6 PCM RMS. The individual shape measure improved on 12–15 of 16 works per cell. Each shape mean retained its direction after dropping any one credited author label. Normalized shape and absolute distribution power weight recordings and frames differently. Absolute HF distribution-error power ranged from −0.0199% to +0.0523% relative to its own control value, with just one interval below zero. Level-error power fell 0.0437–0.7618% in all four intervals.

**The primary replication criterion failed.** Three cells improved both mean MR and HF SC. Only 851/13 had both intervals entirely below zero. At 852/12, 14 of 16 works improved HF SC but two adverse works outweighed them. Source `4edff7e4330d` had HF reference RMS 1.189e-4 (−78.50 dBFS). Its HF SC rose from 1.02730 to 1.03750 and its calibrated HF magnitude error rose from 1.2210e-4 to 1.2331e-4 PCM RMS. Giving each credited author equal weight made this cell's HF SC mean negative, and omitting one author at a time gave either sign. The registered recording-weighted mean remains +0.0534%. The largest absolute magnitude increase occurred on `9f5485a83f2c` (−61.47 dBFS reference HF), from 3.0461e-4 to 3.0633e-4 PCM RMS. On the weakest reference, `054eeff4b549` (−81.16 dBFS), 851/12 HF SC decreased from 0.97874 to 0.97868. Every per-source delta remains available.

**Shape and temporal fidelity diverged.** Within-band signed-magnitude dynamics error rose 0.0110–0.1512%, with all four intervals above zero. Positive-attack relative error rose 0.0031–0.1096%, with both 852 intervals above zero. Coherent HF waveform error rose for all 16 recordings in each of the four cells. The cell-average absolute increases were 8.08e-7 to 9.47e-6 PCM RMS. Paired sub-8-kHz RMS error rose 0.000013–0.000229%. Mid-channel HF SC ranged from −0.0129% to +0.0740%. Side-channel HF SC means rose 0.0108–0.3853%, with all four intervals spanning zero. On clean music, mean shape error rose 0.0613–0.2278%, with all four intervals spanning zero. Mean clean HF magnitude errors rose by 9.79e-10 to 3.63e-9 PCM RMS.

On the shorter, matched MP3 prefixes, direct predicted FFT256 frame shape error fell 0.0689–0.4367%. In the raw overlap-add waveform, evaluation HF shape fell 0.0393–0.2157% and absolute magnitude RMS fell 0.0169–0.1575%. Raw HF SC still rose in all four means (+0.0019% to +0.5350%). The exact training auxiliary fell 0.0567–0.5263% in raw OLA and 0.0510–0.5131% at the same final output prefix, with all eight intervals below zero. Final fusion retained the improvement on this ruler. On full ten-second MP3, MR improved in all four cells with supported intervals. Vorbis MR reversed across schedules. The codec-specific scores are retained separately.

### Comparators and the cost of adding energy

| Four shape endpoints versus | Native MR error change | Native HF SC error change | Native coherent HF waveform error change |
| --- | ---: | ---: | ---: |
| Frozen P74 parent | +0.069% to +0.552% | −0.138% to +0.311% | −0.465% to +0.018% |
| Untreated compressed input | −7.810% to −6.611% | −5.210% to −3.793% | +1.331% to +2.173% |
| Historical legacy | −4.624% to −3.384% | −5.145% to −3.727% | −1.769% to −0.953% |
| Identity model through Rust DSP | −7.017% to −5.808% | −5.042% to −3.622% | +1.492% to +2.335% |

Compared with their own frozen parents, all four shape endpoints had higher mean HF shape error (+0.687–1.265%) and higher HF magnitude RMS error (+0.124–0.629%). The 32-step treatment recovers part of the matched continuation's regression. The larger improvements against untreated audio and historical legacy include the parents' training.

On the multiresolution PCM-power ruler, shape supervision increased predicted HF power by 0.0095–0.1421% while reducing squared HF magnitude error by 0.0272–0.1697%. At the same time, magnitude-weighted phase-interaction power increased by 0.0650–0.5866%. A post-hoc replay applied [P64's symmetric factorization](band-attribution-p64.md) to the full ten-second Fourier transforms on all 192 matched compressed output pairs. Changes in predicted magnitude accounted for 96.6–97.6% of the **mean HF phase-interaction power increase on that ruler**. The angular-distance contribution was positive and smaller in every cell. This is an algebraic identity on frozen outputs. It does not identify a fixed causal share of total restoration error.

### Decision

The experiment establishes a small transferable improvement in gain-independent HF shape and calibrated magnitude over the matched training objective. The 32-step endpoints still lose shape and MR to the frozen parents, worsen coherent HF fidelity across all recordings versus the trained controls, and miss one of the four registered HF SC directions. They remain experimental. The 16 prospective works are now exposed and reserved for rechecks.

A follow-up should test whether supervision of **changes in normalized HF shape between adjacent frames** preserves the observed static shape benefit while reducing transient and within-band dynamics error. Use the original joint objective and the P88 static-shape treatment as separate trained controls. Fix the auxiliary budget, the treatment's static/temporal split and the source-disjoint review before training. Keep absolute PCM errors, weak-energy behavior and the magnitude/angle accounting visible. This tests a different quantity from the existing MR risk on signed changes of absolute bin magnitudes. The blinded listening pack allows an independent listener to judge whether the current numerical tradeoff is perceptible.

### Verification

The study retained 768 normal Rust stereo outputs, 384 short native traces and 4,704 case/stage score rows. All 384 prefix outputs matched the normal replay sample for sample. Across 1,536 full-spectrum stage reconstructions, the worst peak and RMS disagreements were 5.40e-7 and 5.22e-8 PCM. The aggregate CSV has 38,196 rows with all 16 works defined on each. Independent calculations from the per-case metrics reproduced 20 recording-paired means and intervals.

All 64 additional normal replays on the first 44.1 and 48 kHz sources were bit-identical on the measured CPU setup. The 24 compressed endpoint-control waveform differences in this subset spanned 1.49e-7 to 7.21e-6 PCM RMS. The results describe this host's repeatability. Listening scores and production runtime qualification remain outstanding. All 112 blinded PCM24 files were checked against their assigned output and alignment within one quantization step. The full local Python training suite passed 1,025 tests with 269 warnings.

## Reproduction and local evidence

- [Loss implementation](../../training/models/raw_hf_shape.py) and [analytic checks](../../training/tests/test_raw_hf_shape.py) define the exact auxiliary, silence behavior and finite-difference tests.
- [Training runner](../../training/scripts/run_raw_hf_shape.py) registers the panel, training crops, sources, optimizer state and evaluation rules. The original registration, its failed preflight, the factorial frontend diagnosis and the protected evaluation catalog are in `data/runs/raw-hf-shape-p88-20261119/`.
- [Rust feature extraction](../../training/evaluation/native_shape_inputs.py) binds each physical fit input to its PCM hash, rate and feature dimensions. The revised preflight, train histories, persistent optimizer state, all endpoint hashes and the frozen ONNX files are in `data/runs/raw-hf-shape-p88-20261119-v2/`.
- [Evaluation runner](../../training/scripts/review_raw_hf_shape.py) stores recording-paired strict-v2 results in that run's `assessment/` directory. The local `renders/` retain native output, per-resolution diagnostics and intermediate-stage traces. `common-fit.json` contains both objectives on the identical first and last update groups.
- `data/runs/raw-hf-shape-p88-report-20261119/` contains the independent source and control audits, first-gradient and transfer checks, speech recheck, recording-level counterexamples and interval plot. [Listening generator](../../training/scripts/prepare_shape_listening.py) records the source allocation before scoring. The local listening directory is `data/runs/raw-hf-shape-p88-listening-20261119/listening/`.
