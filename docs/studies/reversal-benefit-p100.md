# P100 learning when to reverse a high-frequency correction

The harmonic estimator reduced direct magnitude RMS on three of four recording-separated transfers. The current-hop control reduced it on all four. After Rust streaming reconstruction the harmonic model increased within-band shape-change error in every cell, including against a control that simply retained the observed magnitude on the exact same selected bins. P100 passes one of four complete direct screens, zero of four native compressed-input screens and two of four native clean screens. All weights remain experimental.

## What was fitted

[P99](history-direction-p99.md) measured a 3.83–6.19% direct magnitude opportunity when a reference-informed selector could choose between P97's exact proposal and a physically bounded reversal. P100 fits the value of that decision. Let A be the observed magnitude, F the frozen P97 magnitude, and R the aligned original lossless magnitude. In linear amplitude units the follow correction is f = F−A, the reverse correction is v = clip(A−f, floor, ceiling)−A, and y = R−A. The training target is the reduction in squared error from reversing,

`G = (f−y)² − (v−y)² = (f−v)(f+v−2y)`.

For clean input y is zero. At every shared eligible bin, the estimator fits G/S with weight S, where S = |f−v| (A + |f| + observed HF scale). S is nonnegative, and identical actions contribute zero weight. Pooled FP64 normal equations use the inherited standardized slope ridge of 1e−6. A positive prediction selects reversal. A tie retains the original P97 output exactly. Only a reversal can reach the physical amplitude clamp. Its absolute intervention is bounded by P97's on both roles for every analytic grid point.

The baseline fit uses 15 current-hop coordinates including cutoff, relative bin level, adjacent-bin contrast, the size and direction of the proposed change and the available reversal range. The **harmonic** estimator adds observed magnitudes and peak contrasts at fₕ/4, fₕ/5 and fₕ/6, where fₕ denotes the high-frequency bin's frequency. Log magnitudes are interpolated between FFT bins. The estimator also sees their one-hop changes and interactions with the proposed correction direction. These are partial-frequency cues available in the observed lower band. Pitch labels are unnecessary. Controls include a separately fitted instantaneous harmonic arm, an equal-width arm with all three sampled positions shifted up two FFT bins, and the harmonic coefficients evaluated with the current observation repeated. The latter preserves the underlying generator's true history. Each physical channel has its own preceding spectrum and validity flag. Inactive hops advance the state and the first hop after reset repeats the current observation.

The primary comparison froze 20 exported graphs across two schedules and two P96 generator origins. The frozen P97 ONNX graph supplies the actual proposal, including phase and state. The fits add zero generator optimizer updates. Each schedule reuses 640 paired slots with corresponding aligned clean roles from 80 recordings (512 music and 128 speech draws). The two schedules cover 272.27 and 274.50 seconds of unique supervised multiresolution material. They span nine codec settings, 44.1/48 kHz and mono, left, right, mid and side views. The fit compares shared active bins at or above 8 kHz over hops 89 through the penultimate hop. The inference graph sees only its own input mask.

Each transfer direction uses all 328 slots from 41 music recordings in the opposite schedule after excluding connected fit file, PCM and work aliases. Each recording counts equally after averaging its cases. The native review includes 80 paired and 80 clean mono views plus 16 previously exposed physical stereo AAC works. The cross-schedule subsets contain 24 and 21 recordings respectively. All intervals use 2,000 paired recording bootstrap draws at seed 71. The four cells reuse two transfer panels and earlier research has used this material. Artist independence, further geographic/genre coverage, speech transfer and blind listening remain open.

## Direct spectra and matched controls

All changes below are relative to P97 spectral. Negative error changes favor the listed model. The rightmost columns use the combined harmonic model and Rust DSP.

| Fit / origin | Direct magnitude, current | Direct magnitude, harmonic | Native HF magnitude, harmonic | Native shape-change power | Native attack RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 851 / 12 | −0.209% | −0.211% | +0.295% | +1.611% | +0.430% |
| 851 / 13 | −0.123% | −0.133% | +0.315% | +1.824% | +0.444% |
| 852 / 12 | −0.152% | −0.089% | +0.002% | +0.019% | +0.014% |
| 852 / 13 | −0.009% | +0.023% | −0.021% | +0.021% | −0.004% |

One of the four direct harmonic-versus-P97 intervals and two current-versus-P97 intervals exclude zero in the favorable direction. Only 851/13 beats all five direct comparators. The direct clean bound holds on every slot. Harmonic clean RMS spans 0.000000671–0.000000912 calibrated PCM RMS (−123.5 to −120.8 dBFS). Against P97 the recording means are equal on 851 and fall by 0.00035% and 0.03685% on 852.

The harmonic model switches 14.76–27.78% of movable paired grid bins. Relative to the total squared-error improvement available to an oracle, beneficial switches capture 11.30–15.00% and adverse switches cost 10.25–17.87%. The four net fractions are +3.92%, +2.94%, +0.91%, and −3.32%. The current-only fit has a small favorable mean RMS on 852/13 while mean squared error rises. Both the RMS and power rulers, all adverse recordings, and the four oracle bounds are retained.

A post-score routing audit measures the choice of bins separately from the amount of intervention. Within each slot, it groups bins by the original correction's sign, 8–12/12–16/16+ kHz band and quartiles of the squared distance between the two actions. One random assignment matches the selected count within each group. Another matches expected squared switch power exactly. Neither uses reference errors to assign probabilities. The harmonic selector recovers more net benefit than either random control in every cell. At equal power the random baselines lose 5.95–18.27% of the available benefit, and all four intervals for the learned advantage lie above zero. Choosing bins contains transferable information even in the cell with negative absolute benefit. This comparison supplies a direct-grid mechanism diagnostic.

## Does actual reconstruction improve?

The full harmonic model misses the combined native paired criteria in every cell. All native cross HF magnitude intervals against P97 span zero. For shape-change power and attack, both 851 intervals lie above zero and both 852 intervals span zero. On source `aeb762829e05` at 851/13, native HF magnitude RMS increases from 0.00889588 to 0.00900997. Raw model overlap-add shape-change power already rises 0.008–1.944% in all four cells before localized fusion. Native clean HF magnitude and full PCM are jointly preserved against both P97 and frozen P96 in two cells. The strict clean direct guarantee concerns single-bin amplitude. Full-wave and multiresolution errors also depend on relative phase and neighboring frames.

On the 16 exposed stereo AAC works, all four native HF magnitude means rise 0.097–0.145%, shape-change means rise 0.329–0.737% and attack means rise 0.133–0.284% against P97. All twelve intervals lie above zero. Against untreated compression on that same panel the combined model still lowers all three means. On the native cross mono views it lowers magnitude 1.60–4.78% against untreated compression while increasing shape-change power 0.72–2.91%. Against identity through the same DSP, all three means fall in all four cross cells. Those broader comparisons include the previously trained generator and fusion.

### Same selected bins, two different actions

Eight additional frozen graphs use the exact same learned switches for the current and harmonic selectors. A single ONNX operand change makes their selected bins retain the observed magnitude. The original P97 proposal still passes through everywhere else. Both roles, all generators, source panels, state and DSP are shared. This follow-up was registered after inspection of the primary direct scores.

Against that control, harmonic reversal lowers direct paired RMS in two cells and raises it in two (−0.018% to +0.067%). All four intervals span zero. Reversing raises the direct paired intervention power by 1.56–7.09%, and the direct clean RMS by 11.17–17.17% from a weak baseline. In native cross output, reversal raises shape-change error in every cell (+0.011% to +0.974%) and lowers magnitude error in only one cell. On stereo AAC, reversal raises all three native error means in every cell, with all twelve intervals above zero. The same-mask comparison gives no evidence of a consistent advantage for actively reconstructing with the opposite magnitude correction.

### Where the two error measurements diverge

On precisely the clips used in the native cross comparison, direct shared-bin RMS from the actual Rust predictions falls 0.009–0.329% versus P97 in every cell. The training-grid calculation matches these four differences to 0.00002 percentage points. The raw overlap-add and final PCM results therefore test a different aspect of reconstruction even on the same material.

A second replay partitions pre-synthesis error power into shared and compressed-only editable bins. Shared magnitude power error falls in every cell. On compressed-only bins it rises in both 851 cells and falls in both 852 cells. Over all editable bins magnitude error power falls in three cells. Model phase is identical between arms, yet changing the predicted magnitude changes its interaction with the existing phase error. Expressing complex error as magnitude error plus `4 M R sin²((φ−φref)/2)` shows that this second term increases in every cell. Total coherent error power consequently rises 0.042–2.346% over all compressed-input eligible bins. This locates a measurable tradeoff before overlap-add. Attribution of the complete temporal loss to any single stage would require controlled synthesis interventions.

## Numerical and experimental checks

All 20 exports pass synthetic single/stereo-channel, inactive, silent and reset checks against the independent P97 graph. The actual Rust trace audit covers 900 graph/role/clip replays and 19,272,600 predicted magnitudes. All meet the inherited dB tolerance. Phase and out-of-mask magnitude match exactly. All 18,712,644 predictions that the reference implementation leaves at P97 are bit-identical to P97. The maximum single-bin discrepancy is 3.94e−10 calibrated PCM RMS. Rounding the reversed result to FP32 can exceed the analytic bound in a native bin by up to 2.42e−10 PCM RMS.

The first supplementary power-accounting check used `1−cos(Δφ)` and missed its numerical tolerance on three nearly aligned low-frequency bins in a failing comparison. The maximum discrepancy in that comparison was 2.87e−17 power units. A half-angle formulation avoids the cancellation and passes the same tolerance over the entire panel. The initial script and failure log remain sealed along with the corrected result. The model weights, primary decision and same-mask comparison are independent of this numerical diagnostic.

## Paced Rust streaming

Twenty-four serial native stereo runs replayed one complete AAC excerpt per rate at 44.1 and 48 kHz on an Apple M5 Max running macOS 27.2.1. Each arm covers both fit schedules and both generator origins. Arm order rotates across conditions. The screen includes startup. High QoS and the thread time constraint were applied in every run.

| Arm | Hops | Per-run p99 compute, ms | Worst hop, ms | Worker CPU, % of one core | Process peak RSS, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| P97 spectral | 29,496 | 0.401–1.443 | 1.641 | 11.7–44.3 | 43.2–44.5 |
| Current only | 29,496 | 0.512–1.729 | 2.040 | 13.7–53.9 | 44.4–45.7 |
| Harmonic | 29,496 | 0.444–1.806 | 2.150 | 14.9–56.1 | 44.5–45.7 |

All 88,488 hops were below 5 ms, below the rate-specific hop period (2.902/2.667 ms), and finished by their paced deadlines. The streaming adapter has zero model lookahead and a fixed 256-frame output buffer (5.805/5.333 ms). Physical audio-device latency and live callback scheduling were outside this offline paced screen.

## Decision and reproduction

P100 is a research milestone for learning **where** to intervene. At matched intervention power the selector beats random allocation on the direct grid in all four development cells. The evidence does not qualify a new model for release. To decide whether another fit is warranted, first measure how much rendered improvement is available from the three actions (follow P97, retain the observed bin, reverse) on matched adjacent time–frequency patches. Use aligned original-reference magnitude, within-band change and attack measurements through the actual synthesis path, including bins editable only on the compressed input. Retain direct supervision, clean-input controls and coherent errors. A reference-informed attainable gain would establish a target for learning. Independent evaluation and blinded listening would still be needed for a quality milestone.

The [estimator](../../training/models/reversal_benefit.py), [ONNX composition](../../training/evaluation/reversal_export.py), [registered experiment runner](../../training/scripts/run_reversal_benefit.py), [same-mask action control](../../training/scripts/audit_reversal_abstention.py) and [numerical tests](../../training/tests/test_reversal_benefit.py) are in the training tree. The full Python suite passed 1,080 tests. Independent recalculation checks the primary and same-mask recording means and bootstrap intervals. The frozen inputs, predictions, per-recording results, numerical failure log, timing traces, and final hash manifest are under `data/runs/reversal-benefit-p100-20261120/`. The decision and uncertainty tables are in `decision.json`, `verified-numbers.json` and `abstention/verified-numbers.json`. The graph and timing panels are in `reversal-effects.png` and `timing/summary.json`.
