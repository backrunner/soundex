# P96 clean-reference supervision under localized high-frequency fusion

## Matched comparison

[P95](crossover-attribution-p95.md) identified a specific native policy with better compressed-input reconstruction and worse already-lossless fidelity on the same frozen graph. P96 tests whether training on the actual localized synthesis path can reduce that clean cost. Earlier [P52](physical-preservation-pilot.md) and [P53](balanced-preservation-pilot.md) used raw high-band power and adapter training. This comparison places explicit clean magnitude and whole-waveform targets after the P95 crossover, overlap-add, gating and limiting. The reference on both roles is the aligned original lossless PCM, including samples above the output limiter.

Both training arms start from the four frozen P94 joint endpoints with their accumulated Adam moments. Each repeats the corresponding 32-update schedule, including the same four batches per update, for two P74 origins and two schedules. Each schedule revisits 640 paired views with parallel clean roles, 512 music and 128 speech views drawn from 80 recordings. Unique multiresolution supervision spans 272.27 and 274.50 seconds respectively. Repetition adds zero new source duration. Models have 216,802 parameters. The comparison tests early optimization.

Both arms retain the P94 common direct, raw and ordinary fused objectives, raw static shape term and frozen coefficients. They route the additional paired envelope, magnitude and shape-movement losses through the localized HF synthesis path. On active hops after model warmup, at bin centers of 8 kHz or higher and with native magnitude weight below one, use model magnitude while retaining native phase fusion. Other bins keep the ordinary fusion rule. Training uses physical mono-channel views. The exported graphs run on stereo through the actual native path. Each training example has 80 hops of model warmup and an 89-hop burn before waveform supervision.

Only the treatment adds the arithmetic mean of two clean errors, scaled by P94's existing paired magnitude coefficient. One is the mean HF magnitude RMS across FFT sizes 512, 2048 and 8192. The other is full-band PCM RMS. Both have absolute PCM units. The two terms receive equal numerical coefficients. Their parameter gradients and optimizer effects can differ. The matched control computes the same clean diagnostics without updating from them. No new clean coefficient is selected from observed failures.

## Registered assessment

After freezing all eight endpoints, compare the clean-supervised model under localized fusion against (1) frozen P94 with its original fusion, (2) frozen P94 with the same localized fusion and (3) the matched trained control with localized fusion. The first contrast measures the combined training and policy effect, the second measures the continuation under one inference policy, and the third isolates the added clean supervision. Replay current fusion on trained endpoints as a separate policy check. Include model-only raw output on the mono roles, untreated input, native identity DSP, intervention HF power and the complete protocol-v2 rulers.

For the first contrast, each paired cell requires no higher HF magnitude error and lower within-band shape-change power and attack RMS. Each clean cell requires no higher HF magnitude or full PCM RMS error. Against the trained control the paired errors must all stay level or fall and both clean errors must strictly decrease. Undefined required sources fail the check. The gate uses means. Report 95% paired recording-bootstrap intervals separately, using 2,000 draws and seed 71.

The panel has eighty paired and eighty clean TRAIN slots representing 74 distinct recordings. Own-schedule cells each contain 40 recordings. Cross-schedule cells contain 24 or 21 music recordings outside that continuation's work aliases. Historical training can include them. Sixteen previously exposed stereo AAC works are rechecks. Cells reuse recordings, and intervals describe only their respective panels. No new independent sources or listener ratings enter this study.

## Native results

The eight distinct exported graphs completed all 256 updates. Every step changed parameters. Candidate and trained-control parameter L2 distances at the endpoints ranged from 0.0000961 to 0.000400, versus 0.0279–0.0354 from each starting state. Input-only Rust features were collected for all 1,280 clean schedule slots and matched by PCM hash and physical rate. The 960 preflight and 1,920 endpoint comparisons covered raw, current and localized PCM on both roles. The worst endpoint difference was 5.78e-6 peak and 9.84e-7 RMS across the supervised waveform. Prior limits were 2⁻¹⁴ peak and 2e-5 RMS. These compare the differentiable proxy with Rust. All quality scores below use actual Rust audio.

Percentages below are signed changes in original-reference errors. A negative value favors the clean-supervised candidate. Ranges span the eight recording-weighted TRAIN cells.

| Comparator | Paired HF magnitude RMS | Paired shape-change power | Paired attack RMS | Clean HF magnitude RMS | Clean full PCM RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen P94, current fusion | −0.954 to −0.432% | −2.653 to −0.801% | −0.875 to −0.409% | +0.00594 to +0.23714% | −0.00529 to +0.04216% |
| Frozen P94, same localized fusion | −0.169 to +0.288% | −0.0018 to +0.1684% | −0.0185 to +0.1142% | −0.00317 to +0.10042% | −0.00709 to +0.03077% |
| Matched training without the extra clean loss, same localized fusion | +0.00018 to +0.00060% | +0.000092 to +0.000484% | +0.000042 to +0.000196% | −0.001338 to −0.000009% | −0.000726 to −0.000019% |

Against frozen P94 with current fusion, all eight paired cells pass and zero clean cells pass. The paired magnitude, shape and attack intervals favor the candidate in six, seven and eight cells respectively. All eight clean HF magnitude means increase and seven intervals lie above zero. One clean full PCM mean decreases. On clean source `174a0beb4171` (852/12 own), full PCM error rises from 2.55967e-5 to 3.25124e-5. On compressed source `8f31dbf3a78c` (852/13 own), magnitude RMS rises from 0.00187155 to 0.00190127 despite the favorable cell mean.

Against the matched trained control, eight clean cells and zero paired cells pass. The intervals for clean magnitude and full PCM lie below zero in five and seven cells respectively. All 24 compressed spectral means increase slightly, with three magnitude, two shape-change and zero attack intervals wholly above zero. On `e57f6134e577` (852/13 own), added clean supervision raises paired HF magnitude from 0.01076326 to 0.01076345 PCM RMS. Clean recording `11f2b346c505` also regresses in full PCM, from 4.28698e-6 to 4.28947e-6 in that cell. These small differences do not quantify audibility. The predeclared joint criterion fails.

The matched raw model output shows the same clean benefit in all eight magnitude and full PCM means. Paired raw magnitude regresses in all eight, and raw shape-change and attack improve in only one cell each. The raw clean mean magnitude benefit is 0.0076–0.1096%, larger on that ruler than at the final output. Relative to the matched trained control, native HF intervention power above the compressed input falls by 0.00489–0.00826%. Relative to frozen P94 under current fusion it rises by 5.13–9.35%. Running the new candidate itself under localized versus current fusion improves magnitude, shape-change and attack in every paired mean, while increasing both clean errors in every mean. The evidence distinguishes the larger policy effect from the much smaller learning effect.

Against untreated compression, candidate native magnitude RMS is 1.60–5.50% lower in all eight TRAIN cells. Shape-change power is 0.58–1.17% higher in all eight, and four mean attack errors decrease. Against identity through the same localized DSP, the three paired mean errors fall in all eight. On the sixteen exposed AAC works, paired magnitude, shape-change and attack decrease versus untreated input in all four parent/schedule means. Against the matched trained control, all twelve AAC means increase slightly, with eleven intervals above zero. This material supplies a stereo recheck. The recording-level and full protocol-v2 outputs include coherent, envelope, low-band, relative and absolute rulers and all adverse sources.

## Why the clean loss moves the output

A separate TRAIN-only gradient calculation at the frozen starts covers the complete 32 four-batch groups per schedule and both parent seeds. The added clean gradient is nonzero in all 128 combinations. Its dot product with the paired localized magnitude gradient is negative in 62/64 combinations for schedule 851 and 54/64 for 852. The median cosine is −0.708 and −0.303 respectively. Median clean-to-paired magnitude gradient norm ratios at the actual fixed coefficients are 11.36% and 7.45%. These compare two objective terms before Adam. They do not estimate the fraction of each finite update caused by the clean term.

Rescoring all 128 scheduled batches at every frozen endpoint under common coefficients gives lower clean magnitude and PCM errors in all four matched training contrasts. Paired magnitude increases in all four. The complete common objective including the added clean term decreases in three and increases in one. An objective total alone would conceal the small paired magnitude loss that recurs in native output.

## Overlap of eligible time-frequency bins

A post-screen input diagnostic pairs every compressed and clean slot at equal
source time and checks their original waveforms and rates for exact equality.
On input hops 89 through the penultimate hop it counts HF time-frequency bins
eligible for localized magnitude substitution. On schedule 851, 81.44% of
eligible clean bins are also eligible at the same position on their compressed
counterpart. The corresponding share on 852 is 74.65%. Using compressed bins
as the denominator gives 54.60% and 48.47%. These counts describe eligibility,
independent of prediction strength or error. Both roles have eligible bins on
362/640 and 407/640 matched slots. A further mechanism study can test whether
continuous input features distinguish the required corrections within this
shared support, using recording-separated TRAIN fit and transfer and the
frozen matched controls. The overlap evidence motivates this test before
increasing the clean coefficient or training budget.

## Reproduction and evidence

The [training runner](../../training/scripts/run_localized_fidelity.py) registers and snapshots the P94 starts, P95 native binary, detector, source inventories, loss coefficients and crop bank. Collect both clean feature schedules and complete both preflights before training. Freeze all graphs, then run both endpoint correspondence checks. The [native reviewer](../../training/scripts/review_localized_fidelity.py) registers its scoring source and evaluates the frozen panel. The [objective](../../training/models/localized_fidelity.py) and [regression tests](../../training/tests/test_localized_fidelity.py) cover the physical grid, warmup, role, correct reference, zero and weak signals, gradients and directional finite differences.

Local evidence is in `data/runs/localized-fidelity-p96-20261120/`. The native review retains 5,412 case/path score vectors including reused controls. An independent calculation from per-recording values reproduces 2,112 means and their paired intervals, verifies both registered contrasts and reproduces untreated and current identity scores on all 176 cases. See `decision.json`, `audited-effects.json`, `native-effects.png`, `common-fit-*.json` and `clean-gradient-*.json`. The local Python suite passed 1,063 tests with 269 warnings. Human ratings and candidate real-time qualification remain open.
