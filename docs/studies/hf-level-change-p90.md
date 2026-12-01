# P90 signed high-frequency level changes at fixed static shape weight

## Question and controls

[P89](temporal-hf-shape-p89.md) found that its temporal-shape treatment improved the shape-change component of within-band spectral dynamics while increasing the level-change component. It also halved the static coefficient. P90 holds the full P88 static coefficient fixed and asks whether directly supervising the signed change in HF level improves rises and decays while preserving spectral shape. [P7](energy-objective-audit.md) studied energy compensation and weak bands. [P32](spectrum-priority-study.md) already supervised signed bin-magnitude changes. Neither compared scalar envelope change and frequency-by-frequency change on identical raw HF support during matched full-static continuation.

| Arm | Shared original joint loss | Paired static HF term | Additional paired term |
| --- | --- | ---: | --- |
| Full static | Direct, raw and fused | 0.125 | None |
| Level | Same | 0.125 | 0.0625 × signed change of the HF magnitude norm |
| Bins | Same | 0.125 | 0.0625 × signed change of each HF bin magnitude |

The table gives coefficients after paired-role weighting. The bin comparator uses P32's signed difference, normalization and smoothed RMS on the **same single band** as the level term. The original multiband P32 losses remain inside the common objective. Equal coefficients do not imply equal gradients or parameter displacements.

The two P74 parents start with their original 16,384-update parameters and persistent Adam moments. Each arm runs all 32 updates on each of the two P85 exposure schedules, four batches per update, four music recordings plus one speech recording per batch and corresponding clean roles. Both schedules use 640 paired crops from 80 recordings apiece. Unique supervised durations after warmup and overlap are 272.266 and 274.496 seconds. The 32-step budget reproduces the horizon studied in P88–P89. It tests local optimization and gives no convergence or capacity estimate.

## Supervision and prospective measurement

At FFT sizes 256, 1024 and 2048, compute calibrated one-sided periodic-Hann magnitudes above or at 8 kHz with quarter-window hops. For adjacent frames, the level term measures the error in the signed change of the magnitude vector's L2 norm, in PCM RMS units. The bin comparator measures the L2 error of the signed change vector itself. For either term, average the squared error over time, divide by the example's mean original HF power plus the existing reference-dependent power floor, and take the P32 smoothed square root. All supervision windows are inside one aligned raw waveform after the 80-hop detached history and synthesis guard. The loss adds no streaming lookahead.

Both losses are zero with zero gradient at the correct reference. Silent predictions against modulated reference audio incur positive loss with a zero magnitude subgradient at exactly zero PCM. Spurious changes against a silent reference incur a finite penalty. Tests at both sample rates cover those cases, reversed modulation, same-envelope frequency shifts, weak-energy gradients and directional finite differences. An independent FP64 calculation checks the signed rise/fall errors and the P89 level, shape and cross-power decomposition at evaluation FFT sizes 512, 2048 and 8192.

The source inventory includes current and archived manifests and evaluation reservations. File hashes, decoded PCM hashes and connected work aliases exclude reserved sources from both continuations. The experiment reserves no new works. All endpoint hashes must be frozen before scoring. The TRAIN assessment uses identical original-reference crops on every compared path, including the untouched input, identity model through Rust DSP, historical legacy, frozen parent, original jointly trained continuation and P88 full-static treatment.

| Native diagnostic set per schedule | Schedule 851 | Schedule 852 |
| --- | ---: | ---: |
| First and last four fit batches, recordings | 40 | 40 |
| Music / speech among the fit recordings | 32 / 8 | 32 / 8 |
| Other schedule's first/last recordings outside this continuation's connected works | 24 | 21 |
| Music / speech among these cross-schedule recordings | 24 / 0 | 21 / 0 |

The cross-schedule subset belongs to the training library and may have contributed to earlier parent training. These are real mono physical-channel or derived-channel views. The 80 base slots contain 19 right, 12 left, 19 mid, 12 side and 18 mono views. The separate music recheck reuses every one of the 16 exposed P89 stereo AAC conditions and its original aligned ten-second lossless reference.

The registered decision requires lower native scalar envelope-change RMS, positive-rise error and negative-fall error versus full static, with no increase in squared-Hellinger static shape or in P89 shape-change error power. All five recording means must be defined on both TRAIN subsets at both parents and schedules. This defines a screen for spending a fresh evaluation reservation. The individual recording differences, paired 2,000-resample intervals (seed 71), raw model and full DSP paths, clean roles and AAC rechecks are reported independently of that decision.

## Frontend and optimization checks

Eight checks used the exact P88 Rust frontend tensors for the same PCM crops and parent graphs. The largest raw training/native waveform disagreement was 2.09e-7 peak and 3.05e-8 RMS. The largest absolute discrepancies in the normalized level and bin risks were 9.54e-7 and 2.38e-7. All 80 assessment slots also matched their clean-role PCM exactly after the one-hop supervision alignment.

The first four-batch gradient at each parent and schedule showed substantial agreement between the added level and bin directions (cosine 0.908–0.952). With their registered coefficients, the level-gradient norm was 13.2–31.8% of the bin-gradient norm. Relative to the entire full-static objective, the two norm ranges were 0.62–2.42% and 4.16–7.79%, respectively.

A separate first-step diagnostic scaled the added bin gradient to the measured level-gradient norm on the same TRAIN group before the Adam update. The incremental parameter displacements relative to full static had cosine 0.428–0.501. The matched-gradient bin displacement had 41.1–76.1% of the level displacement norm. The original, unscaled bin intervention produced 2.36–3.21 times the level displacement. These are finite FP32 updates with inherited moments. Equal gradient norms alone do not equalize the realized perturbations. This diagnostic ran once per parent and schedule, outside the registered 32-step comparison.

## Matched fit results

The 12 registered 32-step trajectories completed 384 updates. The four re-trained full-static controls reproduced P88's complete loss histories, model tensors, Adam state and ONNX file hashes exactly. All twenty evaluation graphs were frozen before review. Experimental exports have the same 216,802-parameter architecture.

On the first and last four training batches, the level intervention lowered the exact paired raw level-change loss 0.00343–0.14784% relative to full static in all eight comparisons. The exact bin-change loss fell 0.00035–0.02039% in all eight. The exact static loss rose 0.00058–0.00326% in all eight, despite its unchanged coefficient. The common objective fell in five of eight comparisons. Against the equal-coefficient bin arm, the level arm had lower static loss on all eight groups and lower level-change loss on four. These comparisons use the same loss definitions and PCM windows at all endpoints.

## Native TRAIN results

The table gives level minus full-static error as a percentage of the full-static mean, with the paired 95% recording-bootstrap interval. Negative changes favor level supervision. “Other TRAIN” denotes recordings absent from that 32-step continuation. The intervals describe this panel and have no multiplicity adjustment.

| Schedule / parent | Set | HF level-change RMS, % [95% interval] | Static HF shape, % [95% interval] | All five directions |
| --- | --- | ---: | ---: | --- |
| 851 / 12 | Fit | −0.000275 [−0.000800, +0.000064] | +0.00119 [−0.02359, +0.02647] | Miss |
| 851 / 13 | Fit | −0.000342 [−0.001019, +0.000063] | −0.00237 [−0.01921, +0.01063] | Meet |
| 852 / 12 | Fit | −0.000431 [−0.002105, +0.001409] | +0.00257 [−0.02231, +0.02318] | Miss |
| 852 / 13 | Fit | −0.001485 [−0.003400, +0.000012] | +0.01071 [−0.01352, +0.03769] | Miss |
| 851 / 12 | Other TRAIN | +0.002005 [−0.000331, +0.005970] | +0.01452 [+0.00177, +0.02875] | Miss |
| 851 / 13 | Other TRAIN | +0.000102 [−0.000587, +0.000906] | +0.01238 [+0.00027, +0.02828] | Miss |
| 852 / 12 | Other TRAIN | −0.000067 [−0.000142, −0.000007] | +0.00196 [−0.02377, +0.02868] | Miss |
| 852 / 13 | Other TRAIN | −0.000072 [−0.000252, +0.000056] | +0.00074 [−0.03447, +0.03653] | Miss |

One of eight cell/subset combinations meets the five registered directions. All four fit means have lower calibrated level-change error, with every fit interval spanning zero. Rise error increases in both 852 fit cells. Fall error decreases in all four fit cells, with intervals below zero in both 852 cells. On the other TRAIN recordings, rise error improves in two cells, fall error in two, and static shape in none. In contrast, **shape-change error power** decreases in all eight cell/subset means. Temporal change and static frequency distribution are separate quantities.

The bin control gives a useful second comparison. On the other TRAIN recordings, level beats bins in all four calibrated level-change means (−0.00943% to −0.00039%) and all four static-shape means (−0.09925% to −0.00773%). It has higher within-band shape-change error power in all four (+0.00146% to +0.00925%). Bins itself raises mean static shape and level-change error versus full static in all four cross-schedule cells. Comparing only the two new arms would hide this regression.

The fit music-only level-change signs are favorable in three of four cells. All four fit speech means improve on level-change RMS and worsen on static shape. On clean inputs, cross-schedule level-change means decrease slightly while static shape increases in every cell. Fit-clean MR and HF convergence signs vary with the cell. The underlying cases and absolute PCM errors are retained for all roles.

### Raw predictions and deployment

On raw Rust overlap-add PCM, level supervision reduces calibrated HF level-change RMS in all eight cell/subset comparisons, by 0.00724–0.06976% on the fit recordings and 0.00795–0.01553% on the other TRAIN recordings. The difference shrinks after DSP in every comparison, and reverses in both 851 cross-schedule cells.

A post-hoc replay used all 80 paired TRAIN slots, the same parents, the two matched arms and both subsets. All 500 raw and final waveform pairs reproduced the saved primary PCM exactly. The replay measured the difference between treatments after activity handling, magnitude fusion, phase fusion, wet limiting and final output. The change at magnitude fusion accounted for 65.7–84.1% of the loss of the raw **mean level-change RMS advantage** from raw to final across the eight comparisons. This fraction uses the difference of paired absolute PCM RMS errors on the same support. It describes this fixed stage sequence.

In both 851 cross-schedule cells the level model still had lower mean error just after magnitude fusion. Its error first exceeded full static after phase fusion. For 851/12, expressed in percent of a single fixed raw-control mean, the treatment difference moved from −0.01358% at raw OLA to −0.00184% after magnitude fusion and +0.00196% after phase fusion. Wet limiting had a much smaller incremental effect on this comparison. Those stages and controls retain their deployment settings.

### Exposed AAC recheck and weak references

Across all sixteen exposed stereo AAC cases, the level model improves mean envelope-change RMS in three of four cells (−0.00170% to +0.00007%) and positive-bin attack error in three (−0.00036% to +0.00022%). All four attack intervals include zero. Static shape worsens 0.00213–0.00416%, HF convergence worsens 0.00126–0.00248%, and calibrated magnitude RMS worsens 0.00069–0.00260% versus full static. The HF difference from the untreated signal, measured as whole-excerpt change power, also falls 0.139–0.227% in all four AAC cells. A smaller intervention and a lower coherent error do not establish better spectral restoration.

| AAC comparator for level endpoints | MR error change | HF convergence error change | HF waveform RMS error change |
| --- | ---: | ---: | ---: |
| Frozen P74 parent | +0.211% to +0.728% | +0.379% to +0.700% | −0.423% to −0.284% |
| Original joint trained control | −0.028% to −0.013% | −0.024% to −0.015% | +0.007% to +0.015% |
| Historical legacy | −2.535% to −1.679% | −2.792% to −2.105% | −1.057% to −0.742% |
| Untreated compression | −5.231% to −4.399% | −3.420% to −2.737% | +0.422% to +0.743% |
| Identity model through native DSP | −4.795% to −3.959% | −3.145% to −2.461% | +0.459% to +0.780% |

Recording `174a0beb4171` at 851/12 is a cross-schedule counterexample. Its HF reference level is −44.80 dBFS, and its level-change RMS error increases from 0.00131440 to 0.00131452 PCM. The much weaker reference on crop `852-126-3` (source `a602820c9a8c`) is −163.93 dBFS. There the static shape error moves from 0.835630 to 0.835538, with absolute HF magnitude errors of 7.01e-7 and 7.00e-7 PCM. On AAC work `8c1c744a22ed` (−46.60 dBFS HF), the 852/12 shape error increases from 0.177773 to 0.177817 and magnitude error from 0.00278608 to 0.00278635 PCM. All counterexamples remain in the source-level records.

## Decision and reproduction

P90 fails the predeclared prospective-screen criteria. Keep the endpoints experimental and preserve the remaining source-disjoint works. The level objective improves its own fit target, and its native tradeoffs are smaller than those of the equal-coefficient bin treatment. The mixed cross-schedule transfer and static-shape regressions preclude reserving another evaluation panel for the same raw loss.

The next testable intervention is to move **only the added level term** to the differentiable post-fusion waveform, keeping the original lossless reference, full static weight and actual Rust evaluation fixed. This targets the observed loss of raw benefit through magnitude and phase fusion. A post-hoc zero-update feasibility check used both parents, both schedules and paired/clean roles on the eight previously frozen P88 correspondence inputs. Its worst final training-proxy versus Rust error was 8.94e-8 peak and 7.88e-9 PCM RMS. The largest level-risk difference was 6.26e-7, and all four paired probes had finite nonzero parameter gradients. This establishes numerical feasibility on those mono cases. Matched TRAIN continuations must establish whether training after fusion improves the spectrum and its dynamics. Physical-stereo performance, independent generalization and listening remain unqualified.

- The [loss](../../training/models/hf_level_change.py), [analytic tests](../../training/tests/test_hf_level_change.py) and [independent decomposition](../../training/evaluation/hf_level_change.py) specify the signal, physical units, boundary handling and reference.
- The [training runner](../../training/scripts/run_hf_level_change.py) supports `prepare`, `preflight`, `train --seed 851`, `train --seed 852` and `freeze`. Use the P89 run as `--prior` during preparation. Run the [primary review](../../training/scripts/review_hf_level_change.py) with the same `--output`. The [stage replay](../../training/scripts/trace_hf_level_change.py) takes the completed `--run` and a fresh `--output`.
- `data/runs/hf-level-change-p90-20261119/` holds the frozen implementation, 2,117 registered input/source hashes, optimizer histories, all 12 local endpoints, 20 frozen graph hashes, native outputs and per-case metrics. The primary review scored 2,640 matched raw/normal TRAIN paths, 128 new stereo AAC outputs and 192 retained AAC control outputs, plus untreated inputs. Its 5,776 case/stage rows and source-level adverse cases feed `assessment/` and `decision.json`.
- `data/runs/hf-level-change-p90-report-20261119/` retains the independent reconstruction of 1,080 paired recording means and bootstrap intervals, music/speech strata, first-step controls, native HF change powers, post-hoc replay, fusion-proxy check and `native-effects.png`. The Python suite passed 1,035 tests with 269 warnings. No production runtime qualification or human listening scores were collected in P90.
