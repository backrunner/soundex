# P91 high-frequency level-change supervision after fusion

## Comparison

[P90](hf-level-change-p90.md) improved high-frequency envelope dynamics in all eight raw overlap-add comparisons. Magnitude fusion attenuated the advantage and two cross-schedule means reversed after phase fusion. P91 asks whether moving that same loss to the waveform produced by the differentiable deployment DSP gives better **normal Rust output** against the original lossless PCM.

| Training arm | Common paired and clean loss | Paired static shape coefficient on raw OLA | Added paired level-change term |
| --- | --- | ---: | --- |
| Full static, retained P88 endpoint | Original direct spectra, raw PCM spectra and fused PCM spectra | 0.125 | None |
| Before fusion, repeated P90 endpoint | Same | 0.125 | 0.0625 on raw OLA |
| After fusion, new endpoint | Same | 0.125 | 0.0625 on final fused PCM |

The auxiliary uses the physical Rust input features, input-derived crossover mask, native activity policy, magnitude and phase blend, overlap-add, smooth-knee limiter and wet/dry gate. It uses the same original reference, signed HF-norm changes, FFT sizes 256/1024/2048, reference normalization and weak-band floor as P90. Only the **prediction** passes through the deployment proxy. Both placements supervise the region from hop 89 through the penultimate hop. The 80-hop history and the extra synthesis guards stay outside the loss. Analysis windows add no inference lookahead. The differentiable path operates on independent mono channel views. Normal Rust stereo renders supply the separate AAC recheck.

Both P74 parents (12 and 13) start at 16,384 updates with their own Adam moments. Each arm takes 32 updates on each P85 schedule. Each schedule samples 640 paired crops from 80 recordings, four music examples and one speech example per batch, each with its clean role. After excluding overlap and warmup, these crops contain 272.266 and 274.496 seconds of unique supervised PCM on schedules 851 and 852. The frozen manifests, selected source hashes and connected-work audit cover six existing evaluation catalogs. No new evaluation recording was opened. This is a local continuation experiment.

The first and last four fit batches from each schedule each contribute 20 recordings. The own-schedule panel contains 32 music and eight speech recordings per schedule. The other-schedule panel contains 24 music recordings for 851 and 21 for 852, outside the respective continuation's connected works. Earlier parent training may have exposed those recordings. The secondary stereo AAC recheck uses all 16 previously scored P89 works with ten seconds of aligned original reference per work.

The registered screen has six conditions per parent, schedule and paired TRAIN subset. Against full static, the candidate must lower native level-change, rise and fall RMS and maintain or lower static shape and within-band shape-change power. Against before-fusion supervision, it must also lower native level-change RMS. All metric values must be defined in all eight cells. Comparison tables use paired differences aggregated by recording, then 2,000 bootstrap draws with seed 71. A percentage expresses the change relative to that comparator's observed recording mean. An interval excluding zero describes this sample and does not establish audible relevance.

## Numerics and first update

Before training, both parents were checked on every one of the 80 paired TRAIN slots. Across those 160 model/crop pairs, the largest training-to-Rust difference on raw OLA was 5.72e-6 peak and 9.92e-7 RMS. On final PCM it was 3.22e-6 peak and 2.01e-7 RMS. The maximum absolute differences in normalized level risk were 2.70e-6 and 2.50e-6, respectively. Directional finite-difference tests at 44.1 and 48 kHz also exercise the matched raw/fused paths, clean-target detachment, above-ceiling original samples and zero fused gradient under bypass.

Across the four parent/schedule first updates, the weighted after-fusion gradient had 49.1–68.9% of the before-fusion norm. Their gradient cosines were 0.897–0.980. Relative to full static, the incremental Adam displacements had cosine 0.595–0.699 and the after-fusion displacement had 45.5–65.9% of the before-fusion norm. An additional single step scaled the fused gradient to the raw gradient norm on the same four training batches. The resulting displacement reached 88.6–96.8% of the raw displacement with cosine 0.605–0.702. Inherited moments, clipping and finite FP32 updates are included. This isolated first-step comparison does not predict the full trajectory.

## Endpoint and native results

All eight trajectories completed 32 steps (256 updates). Each update changed at least 206,722 parameters, and all endpoint parameters were finite. The four repeated before-fusion controls reproduced the P90 model tensors, Adam state, step histories and ONNX hashes exactly. The four new models and twenty retained graphs were frozen before Rust scoring. All eight exported P91 endpoints have 216,802 trainable parameters and occupy 1,009,851 ONNX bytes each.

The end-of-training correspondence check covered 320 model/crop pairs. Maximum raw proxy/Rust differences were 5.66e-6 peak and 9.82e-7 RMS. Final differences were 2.68e-6 peak and 1.73e-7 RMS. The maximum normalized level-risk discrepancy on final PCM was 1.78e-6. The primary assessment uses native PCM for both sides of each comparison. The exact rerenders establish repeatability on this CPU, binary and provider. Numerical resolution under another provider or device remains unmeasured. It includes all 500 new TRAIN model/input paths, each independently rendered with tracing on and off and compared sample for sample, and 64 new stereo AAC paths. Including the frozen controls and untreated inputs yields 6,840 case/stage rows.

On the first and last fit groups, after-fusion supervision reduced its own normalized fused level loss by 0.00026–0.00408% relative to full static in all eight comparisons. Before-fusion supervision produced a still lower **fused** loss in every one of those comparisons, with after-fusion placement measuring 0.00061–0.00322% higher relative to the before-fusion control mean. Its advantage was larger on the raw loss. Exact fit loss alone would give an incomplete account of the deployed changes.

| Schedule / parent | Subset | Native level RMS vs full static | Native level RMS vs before fusion | Native static shape vs full static | Six conditions met |
| --- | --- | ---: | ---: | ---: | ---: |
| 851 / 12 | Fit | −0.00011% | +0.00017% | −0.00196% | 5/6 |
| 851 / 13 | Fit | −0.00011% | +0.00023% | −0.00821% | 5/6 |
| 852 / 12 | Fit | −0.00167% | −0.00124% | −0.00657% | 6/6 |
| 852 / 13 | Fit | −0.00142% | +0.00007% | +0.00350% | 4/6 |
| 851 / 12 | Other TRAIN | +0.00022% | −0.00178% | +0.00396% | 3/6 |
| 851 / 13 | Other TRAIN | −0.00012% | −0.00023% | +0.00076% | 4/6 |
| 852 / 12 | Other TRAIN | +0.00001% | +0.00008% | −0.00631% | 2/6 |
| 852 / 13 | Other TRAIN | −0.00002% | +0.00005% | −0.00477% | 3/6 |

**One of eight cells meets the joint screen.** Compared directly with before-fusion supervision, mean static shape error falls 0.00315–0.01162% in all eight cells. Only the two 851 cross-schedule intervals exclude zero. Mean within-band shape-change power rises 0.00009–0.00140% in all eight, with five intervals entirely above zero. Mean calibrated HF magnitude error decreases in all eight and coherent HF waveform RMS increases in all eight. Against full static, all four cross-schedule intervals for scalar level-change RMS include zero. At 851/12 the mean is +0.000223%, with a recording-bootstrap interval of −0.000145% to +0.000854%. At 852/12 the interval for after versus before fusion on the same metric is +0.000004% to +0.000162%. These small differences have no established audible interpretation.

On its own schedule, the fused model reduces mean level-change error against full static in both music and speech at both parents. All four fit-speech means also have worse static shape. The cross-schedule collection contains music only. In the clean-input cross-schedule comparison, level-change RMS falls in all four means relative to full static. Static shape falls in both 852 cells and rises in both 851 cells. The original lossless reference exceeds the native 0.95 limiter ceiling in eight of 80 TRAIN cases (2,389 of 1,699,840 sampled values) and ten of 16 stereo AAC cases (13,643 of 14,736,000). The analysis includes these original samples.

### Analysis windows and the Rust stages

A crossed measurement applied two choices of FFT sizes and two choices of error normalization to exactly the same native PCM. The short-window, normalized corner independently reproduces the training loss. The longer-window, absolute-RMS corner reproduces the registered native envelope ruler. On the other TRAIN recordings, after fusion improves **short-window absolute** mean level-change error against full static in all four cells. With absolute units retained and the evaluation windows 512/2048/8192 substituted, two means improve and two worsen. On short windows the raw-placement control beats after-fusion placement in all eight cells with either normalization. With evaluation windows and absolute units, after-fusion placement wins three of eight. Window choice changes the temporal scale of the question. Relative weighting also changes how quiet recordings contribute.

A six-stage Rust replay reproduced the raw and normal outputs on all 250 eligible new paired TRAIN model/crop paths. Relative to before-fusion supervision, the after-fusion endpoints start with higher raw OLA level-change error in all eight cells. The magnitude fusion stage reduces that difference in every cell. Phase fusion reverses its sign in both 851 cross-schedule cells and the 852/12 fit cell. At 851/12 on the other TRAIN recordings, the after-minus-before difference moves from +0.01345% at raw OLA to +0.00195% after magnitude fusion and −0.00173% after phase fusion, all relative to the same raw-control mean. The primary comparison uses normal Rust output.

### Stereo recheck and individual recordings

All four after-fusion models improve stereo AAC HF convergence, static shape and calibrated HF magnitude RMS against their matched before-fusion control. The respective ranges are −0.00238% to −0.00054%, −0.00402% to −0.00039%, and −0.00271% to −0.00068%. All four convergence and magnitude intervals favor after fusion. Coherent HF waveform error rises 0.00027–0.00108% in all four, with all four intervals above zero. Against **full static**, HF convergence rises slightly in every cell, static shape rises in three, and level-change means split two in each direction. All four level-change intervals against full static include zero. The high-frequency change power relative to untreated input is 0.070–0.196% larger than with before-fusion supervision but 0.016–0.069% smaller than with full static. These playback signals move away from untreated input by different amounts.

| AAC comparator for the after-fusion endpoints | Multiresolution error change | HF convergence error change | HF waveform RMS error change |
| --- | ---: | ---: | ---: |
| Frozen P74 parent | +0.211% to +0.725% | +0.379% to +0.698% | −0.422% to −0.283% |
| Original joint trained control | −0.030% to −0.015% | −0.026% to −0.017% | +0.008% to +0.015% |
| Historical legacy | −2.535% to −1.682% | −2.793% to −2.107% | −1.056% to −0.741% |
| Untreated compressed input | −5.231% to −4.402% | −3.420% to −2.739% | +0.424% to +0.743% |
| Identity model through Rust DSP | −4.795% to −3.962% | −3.146% to −2.463% | +0.461% to +0.780% |

On cross-schedule recording `174a0beb4171` at 851/12 (HF reference −44.80 dBFS), scalar level-change error is 0.001314401 PCM with full static, 0.001314519 with before-fusion supervision and 0.001314419 with after-fusion supervision. Part of the previous regression is recovered. On the weakest recording `a602820c9a8c` (−163.93 dBFS), the corresponding shape errors are 0.835630, 0.835538 and 0.835570, while calibrated magnitude errors are 7.0050e-7, 6.9989e-7 and 7.0010e-7 PCM RMS. The complete per-source records preserve adverse differences and undefined relative metrics.

## How much does a smaller parameter change explain?

The endpoint displacement from the matched full-static model was 24.8–44.1% as large after fusion as before fusion. A post-hoc control took the before-fusion endpoint's parameter direction, measured from full static, and scaled it to the after-fusion endpoint's L2 distance. The scale came entirely from frozen weights. All four diagnostic graphs were exported and frozen before a further 250 paired native TRAIN paths were rendered. FP32 rounding left at most 0.00205% relative mismatch in parameter distance. These interpolated models received zero training updates.

Shrinking the raw-placement displacement alone improves static shape against the trained before-fusion model in seven of eight means and worsens shape-change power in all eight. Compared directly with that distance-matched interpolation, the trained after-fusion endpoint improves static shape in seven of eight means, including all four cross-schedule means. Only one of the eight shape intervals excludes zero. On the other TRAIN recordings, the after-fusion endpoint has higher shape-change power than the interpolation in all four cells and lower level-change RMS in two. The two actual endpoint directions have cosine 0.296–0.553. Distance accounts for part of the tradeoff. Matching a global parameter distance does not equalize frequency response or recreate an optimizer trajectory.

## Which training mismatch should be tested next?

A subsequent zero-update diagnostic differentiated four envelope-change losses on the same fused prediction and original PCM. It crossed the training and evaluation FFT sizes with the current normalized risk and calibrated absolute RMS. Absolute RMS used the vector norm of the signed-change error divided by the square root of its sample count, including a defined zero subgradient at equality. Ordinary and weak PCM at both rates passed directional finite differences, exact-reference checks and an independent calibrated forward comparison.

The first four-batch group gave opposite directions at both 852 parents for normalized training windows versus absolute evaluation windows. The follow-up measured every registered group at the two **frozen starting models**, including those first groups. Each parent/schedule supplied 32 complete four-batch groups. Across 128 comparisons, the cosine between the parameter gradients of the added terms was negative 47 times (9, 8, 15 and 15 by cell). Median cosines were 0.649 and 0.767 on 851 and 0.115 and 0.059 on 852. Holding normalization fixed and changing windows gave 7 negative comparisons. Holding the short windows fixed and changing normalization gave 29. Changing normalization at fixed evaluation windows gave 28. These descriptive counts include correlated batches and the same schedules at both parents. They describe the auxiliary gradients before Adam. They do not establish which objective will produce better trained audio.

The next matched experiment should keep placement after fusion and cross these two factors. Use the current short-window normalized term, evaluation-window normalized term, short-window absolute term and evaluation-window absolute term. Preserve the joint loss, full-static reference, clean-input and weak-band checks, two starts, exposure and update budget. Because PCM RMS and normalized risk have different units, register their scale from training-only gradients before optimization and retain the realized Adam displacement. Judge all endpoints on the same Rust level, shape and transient measures. A fresh source-disjoint evaluation is warranted only when that TRAIN comparison passes its prospective criteria.

## Decision and reproduction

P91 fails its registered native screen. The static-shape gains relative to before-fusion supervision coexist with weaker within-band temporal shape and inconsistent scalar level transfer. The 16 AAC works are exposed rechecks. Independent listening, physical-device testing and production timing were outside this comparison. All endpoints remain experimental.

- The [runner](../../training/scripts/run_fused_level_change.py) supports `prepare` with the completed P90 study as `--prior`, followed by `preflight`, `train --seed 851`, `train --seed 852`, `freeze` and `review`. Each command takes the same `--output`. Use the frozen `source/training` tree as `PYTHONPATH` after preparation. The [review](../../training/scripts/review_hf_level_change.py) verifies the identical untreated score before combining old control and new candidate paths. The [placement tests](../../training/tests/test_fused_level_change.py) exercise both sample rates.
- `data/runs/fused-level-change-p91-20261119/` contains the registration with 2,992 input/source hashes, both full schedules, optimizer states, exports, train/native waveform checks, per-recording comparisons and the original decision. A second isolation audit counted 606 distinct sampled manifest rows and checked all 80 diagnostic slots against the connected-work closures built from 42 inventory files and six evaluation catalogs.
- `data/runs/fused-level-change-p91-report-20261119/` contains an independent recomputation of 1,080 paired recording means and intervals, the native effect plot, per-corpus metrics, FFT-window and normalization comparisons, stage-level comparisons, change-power controls and the separate distance-matched interpolation. The full Python test suite passed 1,037 tests with 269 warnings.
