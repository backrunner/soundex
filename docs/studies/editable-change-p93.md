# P93 signed high-frequency changes on editable native bins

The editable per-bin primary passes **0 of 8** registered comparisons. Against the exact P92 long-window comparator, it improves within-band shape-change power and attack RMS in every paired TRAIN mean. Whole-HF and editable-bin magnitude errors both rise in every mean. The actual modification to compressed high frequencies also shrinks. Against scalar supervision on exactly the same bins, five shape-change means and three attack means improve. The endpoints remain experimental.

## Question and matched comparison

[P92](window-factorial-p92.md) improved editable high-frequency magnitude relative to P91. It also increased within-band shape-change power and attack error on all eight paired TRAIN comparisons. This experiment asks whether supervising the direction of each frequency bin's movement can recover temporal detail while retaining the magnitude gain.

Four objectives cross two choices at fixed placement. One choice is all bins at or above 8 kHz versus the portion editable by the native magnitude crossover on both adjacent frames. The other is the signed change in total band magnitude versus the vector of signed changes in individual magnitudes. All four use the same original clean Rust magnitudes, 256-sample periodic Hann window, 128-sample hop, and one-sided PCM RMS calibration. Two starting checkpoints and two crop schedules give 16 new endpoints. Four additional trajectories repeat the P92 long-window final-PCM objective. Each trajectory takes 32 persistent Adam updates.

The direct spectral, raw reconstruction, fused reconstruction and paired static shape objectives are shared. Each new target replaces the P92 temporal auxiliary. Training through the crossover holds its input-derived weights fixed. The training prediction interpolates observed and generated linear magnitudes under the actual Rust weights. The scalar objective compares the change in the L2 norm of the supported magnitude vector to that of the original. The vector objective compares each bin's signed magnitude change to the original's change. Both return a per-example RMS over adjacent frames, then average over paired examples. Each adjacent pair uses the lesser of its two fusion weights on **both** frames in the editable arms. A moving cutoff therefore contributes zero target change to stationary spectra. The common losses still supervise clean controls and the complete spectrum.

Both supported sample rates use a physical 8 kHz boundary. Frame indices 89 through the penultimate frame supply the loss. Each temporal difference uses two supervised frames. The offline scoring windows of 512, 2048 and 8192 samples and the separate 1024-sample attack analysis add no inference lookahead. The native magnitude target precedes phase fusion, overlap-add and limiting. Every output claim below uses the original lossless reference.

## Data, scale and decision fixed before training

Each schedule supplies 640 paired mono channel-view crops from 80 recordings, with 512 music and 128 speech crops, and parallel clean identity roles. Removing overlap and warmup leaves 272.27 and 274.50 seconds of unique multiresolution supervision on schedules 851 and 852. All 1,280 paired crops were replayed through the frozen Rust frontend to collect original clean magnitudes and effective crossover weights. The degraded features were compared exactly to the frozen P88 inputs. All 80 previously traced first/last slots also reproduced the clean features and weights from P92. The six registered evaluation catalogs retain their prior exclusions.

For each schedule, each auxiliary coefficient matches the median **unweighted parameter-gradient norm** to the weighted P92 long-absolute norm. Calibration uses all 32 four-batch groups at both starting parents, giving 64 group norms per schedule. Scales are frozen before optimizer updates. Repeated groups and two starting points are dependent observations. Equal median gradient norm leaves direction, per-group strength and actual Adam movement free to differ. Factor effects therefore include the registered scaling rule.

| Schedule | Whole scalar | Editable scalar | Whole per-bin | Editable per-bin |
| --- | ---: | ---: | ---: | ---: |
| 851 | 19.08649 | 2.32391 | 15.10918 | 3.73792 |
| 852 | 8.58245 | 2.43452 | 8.18893 | 2.95916 |

The primary endpoint was editable per-bin. In each of eight parent/schedule/subset cells, native shape-change power and native attack RMS must both decrease versus P92 long absolute and versus editable scalar. Whole-HF magnitude RMS on final PCM must be no greater than P92. Fused magnitude RMS in editable bins before overlap-add must remain lower than P91's short normalized post-DSP control, the comparator for P92's documented gain. All six measures must be defined across the entire cell. The prospective decision uses means. The report separately gives paired 95% recording-bootstrap intervals from 2,000 draws with seed 71.

Each schedule evaluates 40 own-schedule TRAIN recordings and the eligible music recordings outside that continuation's connected works on the other schedule, 24 for 851 and 21 for 852. Prior training may have included these works. The 80 paired probe slots represent 74 distinct sources. Clean and compressed roles use identical timelines. Stereo evidence uses the 16 physical stereo AAC works already exposed in P89–P92. Original lossless peak conflicts with the output limiter remain part of the measured error. The panel's artist, region, genre, speech and recording-duration limitations also apply here.

## Frozen-parent checks

Across the complete schedules, 25 of 640 crops on 851 and 17 of 640 on 852 have no shared editable HF bin in their supervised frames. They remain in the averages and contribute zero to the editable auxiliary. The median proportion of HF frame/bin pairs with positive shared support is 63.2% and 59.3%, respectively. On all 640 parent/crop/objective comparisons, training-proxy risk agrees with a separate FP64 calculation from actual fused Rust traces to 6.06e-8 PCM RMS or better. The four old first/last gradient ratios and cosines per schedule also reproduce the P92 probe. One supplemental report writer initially failed to serialize a NumPy integer after measurement. Its original log is retained. A repeat with only the JSON type conversion changed reproduced the measurements and completed the report.

Across the complete frozen-parent population, editable scalar and per-bin gradients point in opposite directions in 4/64 groups on 851 and 5/64 on 852, despite median cosines of 0.984 and 0.969. After the first actual Adam update, the per-bin displacement relative to the full-static trajectory is 60.0–83.9% of the scalar displacement. Their incremental displacement cosines are 0.575–0.676. At step 32 the relative displacement norm ratio spans 0.949–1.105 and the incremental cosine spans 0.697–0.890. The same gradient calibration produces different trajectories.

## Results on original lossless references

The main review scored 2,000 paired/clean TRAIN paths. Every traced raw/normal case also ran through normal Rust inference, with bit-identical final PCM. Another 256 normal outputs cover all 16 previously exposed stereo AAC works. The joint evidence has 14,288 case/stage rows, including retained comparators. On 2,560 endpoint/crop/objective cross-checks, the maximum difference between the differentiable native-grid risk and the independent calculation from Rust fused frames was 5.34e-8 PCM RMS. A separate aggregation verified 4,768 recording-paired differences and bootstrap intervals and reproduced all 48 gate checks.

| Paired TRAIN metric | Mean change vs P92 long absolute | Cells with lower mean | 95% intervals wholly below / above zero |
| --- | ---: | ---: | ---: |
| Within-band shape-change power on final PCM | −0.00682% to −0.00054% | 8/8 | 8 / 0 |
| Attack RMS on final PCM | −0.00176% to −0.00018% | 8/8 | 4 / 0 |
| Whole-HF magnitude RMS on final PCM | +0.00195% to +0.01053% | 0/8 | 0 / 2 |
| Fused magnitude RMS in editable bins before overlap-add | +0.03079% to +0.09845% | 0/8 | 0 / 2 |
| Coherent HF waveform RMS | −0.01091% to −0.00147% | 8/8 | 8 / 0 |

The fourth row uses the 256-sample native grid. Against P91 fused, the comparator that defined P92's editable-bin gain, this magnitude error rises by 0.01228–0.03974% in all eight means, with two intervals wholly above zero. Against full static, it rises by 0.00861–0.03118% in all eight. Against **editable scalar** on the same native support, editable per-bin improves final shape-change power in five of eight means and attack in three. All eight scalar-versus-per-bin attack intervals include zero. Its own trained editable signed-bin ruler is lower than editable scalar in four of eight cells, and lower than whole per-bin in zero of eight. Short continuation and equal median gradient scale leave substantial room between a new training objective and its measured endpoint.

The following columns use percent changes of matched recording means. Every row is a separate schedule, starting parent and TRAIN subset. Magnitude and temporal columns use normal Rust PCM versus P92. The editable column uses fused-frame magnitude versus P91.

| Schedule / parent | Subset | Whole-HF magnitude | Editable magnitude vs P91 | Shape-change power | Attack RMS | Conditions met |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 851 / 12 | Own | +0.00242% | +0.03262% | -0.00056% | -0.00037% | 4/6 |
| 851 / 12 | Cross | +0.00657% | +0.02580% | -0.00304% | -0.00018% | 3/6 |
| 851 / 13 | Own | +0.00195% | +0.02356% | -0.00054% | -0.00030% | 4/6 |
| 851 / 13 | Cross | +0.00759% | +0.02024% | -0.00344% | -0.00027% | 3/6 |
| 852 / 12 | Own | +0.01003% | +0.01387% | -0.00582% | -0.00100% | 3/6 |
| 852 / 12 | Cross | +0.00380% | +0.03974% | -0.00092% | -0.00035% | 2/6 |
| 852 / 13 | Own | +0.01053% | +0.01228% | -0.00682% | -0.00176% | 2/6 |
| 852 / 13 | Cross | +0.00293% | +0.02694% | -0.00098% | -0.00057% | 3/6 |

Raw model-only OLA shows lower shape-change power in five of eight and lower attack RMS in three of eight versus P92. The corresponding final-output means improve in all eight. At each of FFT 512, 2048 and 8192, all eight final-output cells reduce shape-change power and increase the level-change component of signed-bin power. Total signed-change power falls in eight, six and four cells at the three resolutions. Comparing only total change would hide the differing contributions. Factor effects averaged across the other factor associate restricting support to editable bins with lower shape-change power in eight cells (five intervals below zero) and higher HF magnitude error in seven. The per-bin main effect lowers attack in all eight, with one interval wholly below zero. Its interaction with support is positive for attack in eight cells. The simple effect on editable support remains the relevant scalar comparison.

Actual model-plus-DSP HF change power relative to untreated audio falls by 0.062–0.158% on own-schedule TRAIN, 0.062–0.098% on cross-schedule TRAIN and 0.377–0.672% on AAC versus P92. The temporal improvements accompany a smaller intervention. The errors relative to the original show the cost in restored magnitude. On clean TRAIN input, whole-HF magnitude, coherent waveform error and attack RMS all fall in eight of eight means versus P92, with every corresponding interval below zero. Own-schedule speech improves attack in all four means and music in two. Both corpora improve shape-change power in all four. Cross-schedule evidence contains only music.

### Stereo AAC rechecks and counterexamples

All four parent/schedule means across the 16 reused stereo AAC works reduce shape-change power versus P92 by 0.00208–0.00554%, with four intervals below zero. Whole-HF magnitude RMS increases by 0.00537–0.00951%, HF spectral convergence error by 0.00501–0.00832%, and coherent HF waveform RMS improves by 0.00222–0.00564%. All twelve intervals for these three comparisons exclude zero. Attack improves in one of four means and all four intervals include zero.

| Stereo AAC comparator | HF magnitude RMS change | Multiresolution spectral error change | Coherent HF waveform RMS change |
| --- | ---: | ---: | ---: |
| Frozen P74 parent | +0.341% to +0.783% | +0.213% to +0.730% | -0.424% to -0.285% |
| Original matched joint continuation | -0.026% to -0.012% | -0.026% to -0.011% | +0.006% to +0.014% |
| Historical legacy | -2.041% to -1.258% | -2.533% to -1.677% | -1.058% to -0.743% |
| Untreated compression | -3.622% to -2.852% | -5.229% to -4.397% | +0.422% to +0.742% |
| Identity through actual Rust DSP | -3.262% to -2.489% | -4.793% to -3.957% | +0.459% to +0.779% |

Recording `e57f6134e577` in 851/12 cross-schedule music raises original-reference HF magnitude error from 0.01092435 to 0.01092664 PCM RMS and attack from 0.006307059 to 0.006307248, despite the aggregate attack benefit. On the weakest HF reference, `a602820c9a8c` at −163.93 dBFS, one endpoint moves static shape error from 0.835618 to 0.835607 while calibrated magnitude error rises from 7.00570e-7 to 7.00927e-7 PCM RMS. The full source-level records retain adverse values and undefined relative scores. Overlapping cells, small effects, the limited range of recordings and absent blind listening limit interpretation. No fresh evaluation works were consumed and no new real-time measurement or production qualification was performed.

## Prospective follow-up diagnostic on final PCM

Before scoring the new endpoints, a zero-update diagnostic tested two differentiable objectives on the final PCM after DSP. The first is the square root of the mean multiresolution within-band shape-change power. It measures movements of the normalized HF spectrum, weighted by the two adjacent frame levels. The second is positive per-bin flux error at the 1024-sample attack resolution. Both passed correct-reference, silent and weak cases, directional finite differences and independent FP64 forward checks at 44.1 and 48 kHz. The maximum discrepancy from scores on 320 frozen-parent Rust output/metric comparisons was 5.85e-9 PCM RMS.

Across all 128 frozen-parent TRAIN groups, the two resulting parameter gradients point in the same half-space in 128/128 groups (cosine minimum 0.130, median 0.991). Final-PCM shape and P93 editable per-bin gradients agree in 106/128, with a minimum cosine of −0.963. Final-PCM shape and P92 long absolute agree in 46/128, with median cosine −0.761. This quantifies a mechanism a subsequent training comparison could test. All gradients were measured before Adam, and the two origins share schedules. A model trained with these objectives would need its own matched native evaluation.

## Post-screen one-update test and next experiment

After the registered failure, a separate diagnostic kept the entire P92 objective and added the final-PCM shape-change term described above. The two fixed controls were an exact P92 first update and a double-weight P92 envelope update. Each shape coefficient matched the weighted P92 median gradient norm on the same 64 TRAIN groups per schedule, giving 2.15780 on 851 and 1.56151 on 852. The double-envelope control tests an increase in auxiliary weight using the original target. It does not imply equal Adam displacement. No endpoint or recording was chosen by score.

Twelve one-update endpoints were frozen before 480 actual Rust renders. The first 20 paired crops per schedule were fitted by that update. The last 20 were scored separately, yielding eight parent/schedule/group comparisons. Relative to **each** control, the joint update improves both final shape-change power and attack in 8/8 means. All eight shape intervals and three of eight attack intervals lie below zero for each comparator. Final magnitude improves in only 1/8 against each control, on different cells. Consequently 0/8 cells meet all conditions against both controls. In the 852/12 first group, the magnitude error of 0.001406958674 PCM RMS for P92 becomes 0.001406959656; the double-envelope control gives 0.001406957568. The size of this step and its limited exposure preclude claims about a converged combined objective. All per-source differences remain in the supplemental `joint-probe/` evidence.

The next comparison should directly supervise **absolute HF magnitude on final PCM** together with multiresolution shape movement. P93 and the joint probe already establish what happens when an envelope-change term is used to carry the magnitude objective. First test magnitude alone, shape movement alone and the combination on identical crops against the unchanged P92 control, with a fixed TRAIN-only scale rule. Measure the actual update, clean roles, coherent error and HF intervention power versus untreated. Any longer continuation needs evidence of magnitude retention alongside shape and attack on other TRAIN recordings. A fresh generalization and blinded listening evaluation remains a later decision.

## Reproduction

Use [the native input collector](../../training/evaluation/editable_support.py) with both schedule seeds, the P92 run and its supplemental report. Use the [training runner](../../training/scripts/run_editable_change.py) to prepare the study and snapshot the source. Against the frozen snapshot, calibrate both schedules, run both training jobs, freeze all exports and then run the review. The [four loss definitions](../../training/models/editable_change.py), [native scoring and decision](../../training/scripts/review_editable_change.py) and [numerical tests](../../training/tests/test_editable_change.py) are included in the repository.

The local training and scoring records are in `data/runs/editable-change-p93-20261119/`. Recording audits, calibration checks, native treatment power and the frozen-parent follow-up are in `data/runs/editable-change-p93-report-20261119/`. Original recordings and training artifacts remain in ignored local paths.

All four P92 controls reproduce the optimizer, model, 32 step records and ONNX bytes exactly. The review froze 52 distinct graph hashes. The 20 exports have 216,802 parameters each and occupy 1,009,851 bytes each. First-update replays and endpoint geometry are logged against the full-static control. The research snapshot is retained locally. The working-tree runner also verifies each native batch archive on load, supports interrupted input extraction, and checks an existing study registration before any subsequent prepare operation. The numerical objectives and assessment are identical. The final Python suite passed 1,053 tests with 269 warnings.
