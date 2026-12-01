# P89 adjacent-frame high-frequency shape supervision

## Question and controls

[P88](raw-hf-shape-p88.md) found a small reduction in static high-frequency shape error on new stereo music when it added direct supervision of the raw output magnitude distribution. Its effect on attacks and within-band dynamics varied with the continuation schedule. P89 tests whether teaching the signed change of the normalized spectrum from one analysis frame to the next improves those two quantities while retaining the static benefit.

The two P74 magnitude parents begin with 16,384 updates and their original Adam moments. Each receives both complete P85 fresh schedules, 851 and 852. Every trajectory has 32 updates, four batches per update, four music crops and one speech crop per batch, plus the matching clean inputs. The original joint objective includes its existing direct, raw and fused supervision in every arm. Only paired inputs receive the auxiliary. Coefficients below include the 0.5 paired-role weight.

| Arm | Static coefficient | Temporal coefficient | Endpoint provenance |
| --- | ---: | ---: | --- |
| Original joint | 0 | 0 | Four frozen P88 controls, bit-identical to the P85 trained controls |
| Full static | 0.125 | 0 | Four frozen P88 static treatments |
| Half static | 0.0625 | 0 | Four new matched continuations |
| Temporal | 0.0625 | 0.0625 | Four new matched continuations |

Temporal versus full static tests the fixed allocation of the auxiliary coefficient. Temporal versus half static measures the effect of adding temporal supervision at identical static weight. Half static versus full static measures the effect of dilution alone. All four cells share the same native panel. The 32-step budget matches the horizon of the P88 regression. The experiment measures local continuation and transfer at that horizon.

## Objective and native correspondence

Use the three P88 analysis sizes, 256, 1024 and 2048, each with its own quarter-window hop. For each supervised frame, take the calibrated one-sided magnitude at and above 8 kHz, add the common reference-dependent floor coordinate and normalize the augmented vector to unit length. Let `e[t]` be the predicted unit vector minus the original unit vector, including the floor coordinate. The P88 static distance is `0.5 * ||e[t]||²`. The new distance is `0.125 * ||e[t] - e[t-1]||²`, comparing signed half-displacements. Weight each adjacent pair by its mean clean HF power and normalize by the mean pair power plus the existing floor. Average over resolutions and paired examples. The reference is detached. Silent references give zero auxiliary gradient. A missing prediction against a changing reference incurs a positive loss, with a zero magnitude subgradient at exactly zero PCM.

The training frontend uses the P88 Rust input spectra locked to each PCM crop and rate. The raw supervised window and 80-hop detached model history follow P88. Every FFT and adjacent pair lies wholly inside a single supervised crop. The additional analysis contributes no deployment lookahead. The original-reference, time-shifted frequency switch, stationary frequency offset, weak-energy and finite-difference controls passed at 44.1 and 48 kHz. Static values and gradients reproduced the frozen P88 calculation bit for bit in FP32 and FP64 on mixed-rate synthetic inputs. Eight parent/role/schedule checks reproduced the retained Rust raw waveforms within a maximum peak discrepancy of 2.09e-7 and RMS discrepancy of 3.05e-8 PCM. The largest training/native temporal-risk discrepancy was 3.73e-9.

## Reservation and registered decision

Sixteen previously unexposed stereo works were selected from 40 eligible catalog entries, after excluding connected file hashes, decoded PCM hashes and work aliases in processed data, archived manifests and registered evaluations. Training used 606 manifest rows and 1,212 checksum-verified files. Each schedule draws 640 paired crops from 80 music and speech recordings. The unique supervised audio totals 272.266 and 274.496 seconds after warmup and overlap. The panel contains 11 electronic, three ambient and two rock recordings and 15 author credits. This limited panel does not establish independent artists, wider geographical coverage or speech performance.

For each work, three compressed conditions and a clean input share an aligned ten-second original stereo reference. Eight works are scored at each physical rate. All 128 channel/condition residual offsets are zero. The model runs through the normal Rust streaming path, with its measured one-hop DSP alignment. Short MP3 and clean prefixes compare the raw overlap-add stage with the combined native output on identical support. The true identity model goes through the same DSP. The [evaluation protocol](../evaluation-protocol.md) combines codec observations within a recording before bootstrap resampling 16 recordings, 2,000 times with seed 71.

The registered screen requires lower native positive-attack relative error and signed within-band spectral dynamics error versus full static in all four cells. Shape error and calibrated high-frequency magnitude RMS error must also improve over original joint training in all four. The half-static contrast checks attribution. Confidence intervals, absolute PCM errors, coherent fidelity, stereo, clean roles and adverse works stay visible whatever the direction of the means. Sixteen listening trials were allocated across works, schedules, parents, codecs and the clean role before scoring.

## Fit and speech recheck

All eight new trajectories completed 32 genuine Adam updates. The full-static, half-static, temporal and original-joint arms clipped on the same number of steps per cell (2, 3, 2 and 1). Adding the temporal term to half static changed 202,574–203,923 floating-point state entries at the endpoint. On the first full update group its gradient norm was 15.3–57.6% of the half-static gradient norm and 0.077–0.409% of the common-objective gradient norm. Its cosine with the static gradient ranged from −0.935 to −0.548, and with the common gradient from +0.560 to +0.898. This describes four first steps, with no claim about later gradient directions.

All endpoints were rescored on the identical first and last four training batches, including the original context and warmup. Compared with half static, adding the temporal term decreased the exact temporal loss in all eight fit comparisons (0.00074–0.01066%) and increased the exact static loss in all eight (0.00122–0.01349%). Compared with the original joint endpoints, the mixed endpoints still had higher exact temporal loss and lower static loss on all eight fit groups. Neither a nonzero gradient nor a reduced fit loss establishes transfer to native output.

Four previously exposed utterances from speaker p340 were also replayed through every graph. Against full static, all four temporal models had higher compressed-speech MR (+0.0156–0.0284%) and HF convergence error (+0.0294–0.0485%), with lower HF waveform RMS error (−0.0206% to −0.0107%). Against the original joint endpoints, MR and HF convergence improved in all four means. The corresponding clean errors were zero on these clips. The four original-joint replay controls reproduced their historical P85 speech metrics. Four utterances from one speaker only support a same-speaker recheck.

The CPU reproducibility check repeated all four input conditions for the first work at each sample rate and all 12 temporal, full-static and half-static graphs. The 96 repeated native outputs were bit-identical. Across the 24 compressed temporal/full-static comparisons in this subset, the ten-second difference signal ranged from 9.96e-7 to 1.43e-4 PCM RMS. This measures same-host repeatability and signal size. The [listening protocol](../evaluation-protocol.md) supplies the separate perceptual comparison.

## Native stereo results

Each entry is the percentage change in error, with its paired 95% recording-bootstrap interval in brackets. Negative values favor temporal training. Attack and dynamics use full static as the comparator. Shape and magnitude use original joint, as specified before training. Each interval is scaled by the observed comparator mean. The four cells share the same works and the intervals are descriptive, without multiplicity adjustment.

| Schedule / parent seed | Attack vs full static, % | Within-band dynamics vs full static, % | Static shape vs original joint, % | Magnitude RMS vs original joint, % |
| --- | ---: | ---: | ---: | ---: |
| 851 / 12 | −0.00014 [−0.00159, +0.00107] | −0.00233 [−0.00475, −0.00043] | −0.01447 [−0.02107, −0.00875] | −0.00502 [−0.00846, −0.00198] |
| 851 / 13 | −0.00123 [−0.00323, +0.00033] | −0.00396 [−0.00702, −0.00162] | −0.01643 [−0.02370, −0.00961] | −0.00582 [−0.01045, −0.00171] |
| 852 / 12 | −0.01220 [−0.03729, +0.00327] | −0.02722 [−0.05998, −0.00751] | −0.09959 [−0.13589, −0.06608] | −0.02736 [−0.05039, −0.00364] |
| 852 / 13 | −0.02013 [−0.04545, −0.00434] | −0.03736 [−0.06940, −0.01677] | −0.09495 [−0.13315, −0.05938] | −0.02172 [−0.04823, +0.00613] |

All four cells meet all four registered mean directions. Every dynamics and static-shape interval favors treatment. One attack interval and three magnitude intervals exclude zero. Removing any single work preserves all four dynamics directions. In the weakest attack comparison (851/12), 10 of 16 works have higher attack error and omitting any one of three particular works reverses the overall direction. Giving each of the 15 author credits equal weight preserves the four attack and dynamics directions.

### Effect of adding temporal supervision

At identical half-static weight, the new temporal term lowers within-band dynamics error 0.00063–0.00271% in all four cells, with all four intervals below zero. Positive-attack error also decreases in all four means (0.00020–0.00152%), with two intervals below zero. On the same recordings, adding the term increases static shape error 0.00323–0.00645%, with all four intervals above zero.

Taking the observed temporal-minus-half-static difference as a fraction of temporal-minus-full-static on the same dynamics scale gives **26.9%, 19.8%, 6.7% and 7.3%**. Reducing the static coefficient accounts for the remainder along this specific comparison path. The fractions describe the three observed endpoints per cell. A different static weight could change the temporal effect.

Relative to full static, the mixed treatment increases static shape error 0.0209–0.1090% and HF envelope error 0.0140–0.1332%. Relative to original joint it improves static shape and calibrated magnitude, while signed dynamics error increases 0.00113–0.03240% with four intervals above zero. The exact temporal auxiliary also has lower native risk than both static controls and higher risk than original joint. Native positive-attack error increases on AAC in all four full-static comparisons. MP3 has the strongest dynamics gains. Clean-input MR, HF convergence and shape improve in every comparison to full static, while one clean attack mean increases 0.110%.

On matched MP3 prefixes, the raw overlap-add stage already has lower dynamics error (−0.1192% to −0.0064%) and higher static shape error (+0.0289% to +0.2033%) than full static. The same prefixes after native DSP retain both directions (dynamics −0.0985% to −0.0050%, shape +0.0273% to +0.1966%). All 640 trace prefixes reproduce the normal output sample for sample.

### Energy, shape and coherent fidelity

A diagnostic registered before scoring decomposed the signed HF magnitude changes at the independent protocol's FFT sizes of 512, 2048 and 8192. For a magnitude vector `m = r*u`, with norm `r`, use the exact identity `Δm = Δr * midpoint(u) + midpoint(r) * Δu`. Subtract the original reference components from the corresponding predicted components. Their squared errors plus their signed cross term reproduce the native signed-dynamics error power at each resolution. All 1,728 case/model/resolution calculations reproduce the stored protocol RMS. Power is averaged across resolutions, codecs and recordings. This absolute PCM-power accounting and the independently normalized dynamics ruler in the table use different denominators.

Against either static control, the temporal model reduces shape-change error power and increases level-change error power in all four cells. The shape-change and total-power intervals favor temporal in all eight comparisons. Six of the eight level-change intervals show an increase. This identifies a concrete remaining error in how quickly HF energy rises and falls. The AAC attack regressions are measured separately at the codec level.

The temporal models reduce predicted HF power 0.0078–0.0791% and coherent HF waveform error 0.0066–0.0589% versus full static. Side-channel complex error decreases 0.0059–0.0612%. HF phase-interaction power falls on every work in each full-static comparison. On the ten-second rectangular Fourier ruler, the symmetric magnitude factor accounts for 96.2–96.6% of the mean interaction decrease. The angular factor has the same sign in all four cells. See [P64](band-attribution-p64.md) for the two-factor identity. These changes describe the observed signals and do not determine audible importance.

### Reference levels and counterexamples

The source with the largest attack regression in all four temporal/full-static comparisons was *wrist watch* (`9dc453fb7a78`). At 852/12 its attack error rose from 0.482797 to 0.483011 relative to the original, or from 0.00100839 to 0.00100884 PCM RMS. On *A Pinch of That* (`8ab6e323ddf6`), the weakest reference, the HF RMS is 5.71e-5 PCM (−84.86 dBFS). At 852/12, temporal has 0.999222 relative attack error and 7.32e-6 PCM RMS absolute attack error (−102.71 dBFS). The full-static relative error was 0.999161. Every adverse recording is retained in the paired JSON, including these near-silent bands.

| Temporal endpoints compared with | MR error change | HF convergence error change | Coherent HF waveform error change |
| --- | ---: | ---: | ---: |
| Frozen P74 parent | +0.096% to +0.280% | +0.174% to +0.443% | −0.595% to −0.051% |
| Original joint trained control | −0.010% to +0.002% | −0.020% to −0.005% | +0.004% to +0.051% |
| Historical legacy | −2.957% to −2.673% | −3.532% to −2.897% | −1.186% to −0.210% |
| Untreated compression | −6.257% to −5.983% | −5.816% to −5.196% | +1.872% to +2.877% |
| Identity model through native DSP | −5.922% to −5.647% | −5.585% to −4.963% | +1.900% to +2.906% |

Static shape error also increases 0.497–1.602% versus the frozen parents. The improvements against legacy and untreated compression include the parents' training history.

## Decision and reproduction

P89 meets the registered mean-direction screen on this panel. The temporal term transfers a small within-band dynamics gain beyond static-weight dilution, with a concurrent static-shape cost. Three attack intervals include zero, all four mixed models lose static shape and HF convergence to the frozen parent, and human ratings are outstanding. The weights remain experimental. These 16 works now count as exposed for future evaluations.

The next diagnostic should keep the full P88 static coefficient fixed and target the missing **change in high-frequency energy during attacks and decays**. Use matched TRAIN crops to test whether correcting the level component can improve calibrated energy changes without undoing shape changes. Compare with the existing signed-bin-magnitude loss and full-static continuation. Retain the AAC counterexamples as rechecks. Reserve new works only after the TRAIN diagnostic supports a distinct intervention. The present calculation identifies the component to test without establishing that another loss will fix it.

- [Loss](../../training/models/raw_hf_shape.py), [analytic controls](../../training/tests/test_temporal_hf_shape.py), [training](../../training/scripts/run_temporal_hf_shape.py) and [native review](../../training/scripts/review_temporal_hf_shape.py) implement the study.
- The local run is `data/runs/temporal-hf-shape-p89-20261119/`. It retains the prospective catalog, source snapshot, draw schedules, checksums, preflight, optimizer states, ONNX hashes, 1,280 full native outputs, 640 raw prefixes, 2,656 case/stage score rows and all per-resolution scores.
- The `assessment/` directory contains 26,100 paired metric estimates, each covering all 16 works with zero undefined sources. The independent audit reproduced 360 recording-level means and 95% intervals from the individual score files.
- `data/runs/temporal-hf-shape-p89-report-20261119/` retains the source isolation audit, endpoint checks, fit gradients, speaker recheck, numerical repeats, recording influence, power decompositions, interval figure and test log. All 1,029 Python tests passed with 269 warnings.
- The locally playable listening study is `blinded/listening/index.html` under the run. It includes 16 trials across the four cells and input conditions, the original reference, untreated input, both static arms, temporal, original joint, parent, hidden reference and anchor. All 144 PCM24 files match the aligned signals within one quantization step. No human ratings or device latency qualification were collected.
