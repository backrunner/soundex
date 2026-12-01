# P92 training windows and reference weighting for high-frequency level changes

The primary long-window, absolute-RMS objective passes **0 of 8** prospective TRAIN comparisons. Compared with the matched P91 short-normalized control, it reduces native calibrated magnitude error in all eight, including the frequency bins where Rust admits generated information. Seven of eight mean envelope-change errors fall, but all eight recording intervals include zero. Mean within-band shape-change power and calibrated attack error rise in all eight. The candidates remain experimental.

## Experiment

[P91](fused-level-change-p91.md) found that the gradient of its fused short-window normalized loss and the gradient of a calibrated evaluation-window loss formed an obtuse angle in 47 of 128 frozen-parent training-group comparisons. P92 trains the four combinations. It asks which differences survive optimization, Rust magnitude and phase fusion, limiting and playback synthesis.

| Arm | FFT sizes, samples | Error for each example | Coefficient on schedule 851 / 852 |
| --- | --- | --- | ---: |
| Short normalized, the P91 fused control | 256, 1024, 2048 | Reference-normalized | 0.0625 / 0.0625 |
| Long normalized | 512, 2048, 8192 | Reference-normalized | 0.0625 / 0.0625 |
| Short absolute | 256, 1024, 2048 | Calibrated PCM RMS | 31.733699 / 8.389681 |
| Long absolute, registered primary | 512, 2048, 8192 | Calibrated PCM RMS | 31.733699 / 8.389681 |

All four use the signed difference of the high-frequency magnitude-vector norm at adjacent quarter-window hops. The prediction is the differentiable post-fusion waveform. The target is the original aligned lossless waveform. The absolute arm takes the RMS of the difference of these signed changes, then averages resolutions. Its long-window version reproduces the native protocol's calibrated envelope-change ruler on identical PCM. The normalized arms retain the reference HF power denominator, full-reference power floor and smooth norm from P90. Normalization therefore changes both the relative weights of examples and weak-error smoothing. Changing windows also changes the duration of each difference and the number of frames and transients sampled. Each arm retains the same direct clean-spectrum, raw and fused reconstruction objectives and the same 0.125 raw static-shape coefficient.

The scale rule uses only the respective schedule's 32 four-batch groups at the two original frozen parents. The ratio of the median short normalized gradient norm to the median short absolute norm converts the 0.0625 coefficient to PCM units. The coefficient stays fixed within each schedule for both absolute arms. The median long absolute gradient norm was 1.60 and 1.53 times the short absolute norm, respectively. This difference is part of the measured fixed-coefficient window effect. Individual group ranks and parameter directions also differ. Relative to the short normalized gradient norm on the same group, the weighted long absolute norm ranged from 0.11 to 26.36 times on 851 and from 0.09 to 24.93 times on 852.

Both P74 parents start at 16,384 updates with their persistent Adam moments. All four arms receive 32 continuation updates on each schedule, totalling 16 trajectories. Each schedule supplies 640 paired crops from 80 training-library recordings, with 512 music and 128 speech crops plus corresponding clean roles. After excluding duplicated and warmup samples, the two schedules contribute 272.266 and 274.496 seconds of unique supervised PCM. The comparison diagnoses a local training intervention. It supplies no capacity or convergence estimate. The largest 8192-sample window fits wholly inside the supervised PCM. This training analysis adds no deployment lookahead.

## Prospective decision and scoring

The long absolute arm is the predeclared primary because its loss has the same units and windows as the deployed envelope-change metric. All eight paired TRAIN cells (two starts, two schedules, two recording subsets) must meet seven directions in normal Rust output. Compared with full static, the primary must lower level-change, rise and fall RMS and maintain or lower static HF shape error, shape-change power and calibrated attack RMS. Compared with P91 short normalized, it must also lower level-change RMS. All required source scores must be defined. Both other interventions are assessed under the same rules for interpretation. They cannot replace the predeclared primary after scoring.

Each schedule's 40 own fit recordings comprise 32 music and eight speech examples. The cross-schedule subset contains 24 music recordings for 851 and 21 for 852 outside that continuation's connected works. Earlier parent training may have seen them. The two sets of 40 fit crops contain 74 distinct recordings in total. All 16 previously exposed P89 stereo AAC works remain a secondary recheck. No evaluation source was added to training or calibration. File/PCM/work-alias isolation and all six evaluation catalogs were checked against the sealed prior inventory.

Each comparison first pairs cases and averages within recording. Intervals use 2,000 recording-bootstrap draws with seed 71. Simple contrasts compare windows at each normalization and weighting at each window set. The window and weighting main effects each average their two simple effects. The interaction subtracts the normalized long-minus-short effect from the absolute long-minus-short effect on the same recordings. Undefined scores in any corner exclude that source from the corresponding factorial estimate and remain listed. Charts express these effects relative to a common short-normalized mean. The recording intervals describe these diagnostic sets; they do not adjust for multiple comparisons or establish audibility.

Before training, all 160 parent/crop pairs (80 slots, two parents) passed the existing native-proxy PCM bounds at both raw and final stages. Maximum RMS differences were 9.92e-7 raw and 2.01e-7 final. Independently implemented absolute long-window losses agreed on the same actual Rust PCM to within 1.87e-17. Tests include both sample rates, ordinary and weak signal, identity and silent originals, detached targets, finite differences and an explicit two-window minimum. They also exercise missing recording scores in the factorial interaction and the same-coefficient requirement across windows.

## Training and native outcomes

All 512 updates completed. The first genuine Adam updates reproduced the training telemetry exactly. Relative to a full-static first step, the long absolute displacement was 0.388–0.562 times the short normalized displacement, with cosine 0.177–0.575. At the 32-step endpoints, the corresponding distance ratio was **2.22–5.70**, with cosine 0.120–0.305. Matching the calibration medians does not match the realized optimizer trajectory. On the first and last four fit batches, long absolute's own loss fell against full static in 8/8 comparisons (0.000038–0.01197%) and against short normalized in 6/8. The short normalized loss itself favored long absolute in only 1/8 against the P91 control.

Endpoint correspondence covered 640 model/crop pairs on both raw OLA and final PCM. Maximum training-to-native RMS differences were 9.82e-7 raw and 1.73e-7 final. On normal Rust PCM, the independent long-window energy-change RMS agreed to within 1.83e-17. The primary review scored 1,500 new paired/clean TRAIN paths, each traced and rendered normally with identical PCM, and 192 new stereo AAC outputs. The combined review contains 10,032 case/stage rows. Local exact rerenders address reproducibility on this CPU and provider. They supply no cross-platform numerical bound.

| Schedule / parent | Subset | Level-change RMS vs full static | Level-change RMS vs P91 | Static shape vs full static | Attack RMS vs full static | Checks met |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 851 / 12 | Fit | −0.000120% | −0.000015% | −0.00789% | +0.000187% | 5/7 |
| 851 / 13 | Fit | −0.000115% | −0.000001% | −0.00869% | +0.000153% | 5/7 |
| 852 / 12 | Fit | −0.006167% | −0.004499% | −0.02278% | +0.000338% | 5/7 |
| 852 / 13 | Fit | −0.002821% | −0.001402% | −0.02760% | +0.000560% | 4/7 |
| 851 / 12 | Other TRAIN | +0.000020% | −0.000203% | +0.00474% | +0.000256% | 2/7 |
| 851 / 13 | Other TRAIN | −0.000624% | −0.000500% | −0.00579% | +0.000352% | 5/7 |
| 852 / 12 | Other TRAIN | +0.000015% | +0.000007% | +0.01496% | +0.000254% | 1/7 |
| 852 / 13 | Other TRAIN | −0.000218% | −0.000198% | −0.00333% | +0.000416% | 4/7 |

Only the long normalized secondary arm meets all seven directions in one cell (851/12 fit). Short absolute passes zero cells. The full result for each endpoint and all relatives is retained.

### Separating the two factors

Across the eight paired TRAIN cells, making the windows longer lowers mean native level-change RMS in six and switching to absolute RMS lowers it in five, averaging over the other factor. All sixteen main-effect intervals on that metric include zero. In contrast, **both main effects increase within-band shape-change error power in every cell, and the interaction increases it further in every cell**. All 24 corresponding intervals are entirely above zero. This is evidence of a repeatable tradeoff across these starts and schedules. Cells reuse recordings and do not constitute 24 independent tests.

On other-schedule music, the short absolute arm improves level-change RMS against the short normalized arm in all four means, while long normalized improves two. Neither change yields an interval excluding zero for that comparison. All three interventions raise calibrated attack RMS against short normalized in all four cross-schedule means. The interaction for static shape has mixed or unresolved evidence; the static spectrum and its changes over time should be read separately.

### Model output, restored signal and clean inputs

Compared with the P91 control, long absolute decreases calibrated HF magnitude error in all eight raw and all eight final paired means. Raw OLA level-change RMS falls in only two means versus seven after DSP. In normal playback, calibrated magnitude RMS falls by 0.00075–0.00747%, while relative HF spectral convergence rises by 0.015–0.376% in all eight means. The absolute ruler and the per-recording reference-normalized ruler weight errors differently. The relative convergence intervals all include zero. Coherent HF waveform RMS rises 0.00086–0.00856% with all eight intervals above zero. Shape-change power rises 0.00019–0.00505% with all eight intervals above zero. Attack RMS rises 0.00019–0.00158% with four intervals above zero.

The gain on compressed inputs does not transfer to already-clean input. Across all eight matched clean TRAIN means, calibrated magnitude RMS, level-change RMS and attack RMS increase versus P91. All clean attack intervals are above zero. On own-schedule speech against full static, two level-change means improve and two worsen, while all four attack and shape-change means worsen. On own-schedule music, the four level-change means improve and attack splits two each way. The cross-schedule panel contains no speech. All comparisons use the original recording, including the above-limiter peaks documented on the identical P91 inputs.

### Exposed stereo AAC

On the 16 stereo AAC rechecks, all four long absolute endpoints improve mean level-change RMS (0.00036–0.00197%), static shape (0.00261–0.01180%), HF magnitude RMS (0.00078–0.00602%) and HF convergence (0.00104–0.00594%) versus P91. All sixteen associated recording intervals favor treatment. Shape-change power worsens 0.00038–0.00419% and coherent HF waveform RMS worsens 0.00042–0.00427%, with all eight of those intervals above zero. Attack RMS improves in three of four means versus P91, and all four intervals include zero. The actual HF change power relative to untreated input is 0.063–0.469% greater than with P91. The paired fit and cross-schedule means also show a greater intervention. These spectral gains do not arise from simply leaving more of the compressed input unchanged.

| AAC comparator for long absolute | Multiresolution error change | HF convergence error change | Coherent HF waveform RMS change |
| --- | ---: | ---: | ---: |
| Frozen P74 parent | +0.207% to +0.724% | +0.373% to +0.697% | −0.421% to −0.279% |
| Original joint trained control | −0.035% to −0.016% | −0.031% to −0.018% | +0.008% to +0.019% |
| Full static | −0.0061% to −0.0012% | −0.0052% to −0.00094% | +0.00030% to +0.00354% |
| Historical legacy | −2.539% to −1.683% | −2.798% to −2.108% | −1.056% to −0.737% |
| Untreated compressed input | −5.235% to −4.403% | −3.426% to −2.740% | +0.424% to +0.747% |
| Identity model through Rust DSP | −4.799% to −3.963% | −3.152% to −2.464% | +0.461% to +0.784% |

### Numerical sensitivity and adverse recordings

The 21,248-sample supervised TRAIN crop yields only six adjacent changes at FFT 8192. Moving each analysis start by 0, ¼, ½ and ¾ of its hop preserves the primary-minus-P91 level-error direction in all four cross-schedule cells but reverses it for the two 851 fit cells at one or more offsets. The cross-schedule signs also persist when all offsets use equal frame counts. Leaving out a single recording can reverse some cross-schedule means. For example, 851/12 versus P91 has an observed difference of −5.69e-10 PCM and a leave-one-recording-out range of −1.36e-9 to +1.99e-10. No offset or recording was selected for the decision.

Cross-schedule recording `174a0beb4171` at 851/12 has HF reference RMS 0.005757 (−44.8 dBFS). Level-change error increases from 0.001314401 PCM with full static and 0.001314419 with P91 to 0.001314436 with long absolute. Recording `4ea23cb67ab5` increases attack RMS from 0.000942986 to 0.000943007 versus full static. On the weakest original HF reference, `a602820c9a8c` at −163.93 dBFS, shape error moves from 0.835630 to 0.835618 versus full static, while calibrated magnitude RMS rises from 7.00503e-7 to 7.00570e-7 PCM. Small absolute signals and large relative errors remain visible in the per-recording records.

## What the native crossover can change

Before scoring endpoints, the frozen Rust binary traced each of the 80 paired compressed inputs and the corresponding clean original. On the 256-point frontend grid, bins at or above 8 kHz were partitioned using each hop's effective magnitude-fusion weight. Zero means retained compressed magnitude, one means full generated magnitude, and intermediate values blend the two. All energy and magnitude-error shares use one-sided periodic-Hann calibration. They describe the native frame grid before output limiting and reanalysis.

| Median per crop over 80 slots | Share of HF time/frequency bins | Share of original HF power | Share of untreated squared HF magnitude error |
| --- | ---: | ---: | ---: |
| Retained compressed magnitude | 20.9% | 81.6% | 48.8% |
| Crossover blend | 6.0% | 1.8% | 3.9% |
| Full generated magnitude | 72.7% | 8.5% | 45.2% |

The proportions sum to one within each crop. The median of each column component is taken separately. Two crops had no editable HF bin in the measured region. The median retained share of original power on the cross-schedule music crops was 70.1% for 851 and 71.5% for 852. A whole-HF envelope can therefore be heavily influenced by energy that the magnitude crossover preserves, even when considerable compression error lies in the generated region. A fusion weight measures routing and does not by itself identify missing information.

A separate zero-update diagnostic compared two signed-change losses on the same **post-crossover magnitude frames** and original clean spectra at the native 256-point window and 128-sample hop. One uses all HF bins. The other uses the lesser of the two adjacent hops' effective magnitude weights on both frames, so a moving cutoff alone cannot create a reference transient. Matched all-one support reproduces the whole-HF loss and all-zero support contributes zero. Ordinary/weak directional derivatives and the exact-target zero gradient were checked. On all 160 frozen-parent/crop traces the maximum differences from an independent Rust-feature calculation were 8.03e-9 and 6.06e-8 PCM RMS for the two losses.

Across the first and last four-batch groups at both parents and schedules, restricting support changed the gradient direction (cosine −0.934 to +0.999) and enlarged its norm by 2.67–22.76 times. The whole-versus-editable cosine was negative in two of eight groups. This is a feasibility result for a distinct training intervention. Neither the group gradients nor the original-power shares establish a gain on restored output.

Across 1,250 additional paired Rust traces, every raw/final waveform and input-derived mask reproduced. Long absolute lowers the mean **direct** HF magnitude error against P91 by 0.00055–0.01481% in all eight cells. After magnitude fusion, the corresponding magnitude error restricted to editable bins decreases by 0.00499–0.05865%, with two intervals entirely below zero. Magnitudes in preserved bins give zero treatment difference on this grid. The within-support 256-point envelope metric also improves in all eight means. Final waveform analysis still finds adverse temporal shape and attack. The editable region itself contains measurable restoration effects.

## Decision and next comparison

P92 fails its prospective TRAIN screen. Its 16 stereo works are exposed, and no source-disjoint or listening evaluation was triggered. All P92 weights remain local experimental endpoints.

The next experiment should test signed **per-bin** changes on the frequencies the native crossover can modify. Compare the vector target with a scalar envelope-change target on the same shared editable support. Keep a whole-HF comparator at the same native frame grid, the P92 long absolute arm as a spectral reference, and the full-static and clean controls. The [P90 bin experiment](hf-level-change-p90.md) used normalized whole-band changes before fusion. This comparison changes the target's support while controlling the domain, windows, optimizer exposure and calibrated units. Report whole-band and editable magnitude, coherent errors, clean roles and actual native shape-change and attack alongside the scalar envelope.

A post-screen zero-update check used both parents on the eight first/last groups. A constant-envelope frequency-redistribution example has zero scalar error and positive vector error. The vector target passed directional finite differences on ordinary and weak signals and exact-reference, all-zero-support and moving-cutoff checks. Relative to the scalar gradient on identical editable support, the vector norm ranged from 9.6% to 76.0% and the cosine ranged from −0.119 to +0.996. Any training comparison needs a predeclared TRAIN-only scale and a measurement of realized Adam displacement. Overall restoration, independent generalization, production timing and human preference remain unqualified.

## Reproduction and evidence

The [training runner](../../training/scripts/run_window_factorial.py) takes `prepare --output <new-run> --prior <P91-run> --evidence <P91-report>`. Use the frozen `<new-run>/source/training` on `PYTHONPATH` for `preflight`, both `train --seed` commands (851 and 852), `freeze`, and `review`, each with the same output directory. The [loss](../../training/models/hf_window_objective.py), [recording-paired review](../../training/scripts/review_window_factorial.py) and [tests](../../training/tests/test_hf_window_objective.py) specify signal units, factor coding, undefined scores and the registered decision.

The local run is `data/runs/window-factorial-p92-20261119/`. Its registration includes 3,696 source/input hashes and the fixed gradient-derived coefficients. The frozen controls include the P74 parents, the original joint continuation, full static, earlier raw-placement and post-fusion endpoints, legacy and identity DSP. The four retrained P91 controls reproduce the entire step histories, model tensors, Adam states and exported graph hashes exactly. All 16 new exports have 216,802 parameters and occupy 1,009,851 bytes each. Thirty-six distinct graphs were frozen before review.

The supplemental evidence is in `data/runs/window-factorial-p92-report-20261119/`. It includes independent recomputation of 6,048 recording-paired estimates and intervals, original-reference HF intervention power, first-step and endpoint displacements, actual Rust crossover masks, native feature and waveform replays, music/speech strata and analysis-origin sensitivity. The full Python suite passed 1,042 tests with 269 warnings.
