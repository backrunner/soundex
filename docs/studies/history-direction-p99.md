# P99 predicting the direction of a high-frequency correction

Adding the preceding observed spectrum changed the direction of real corrections and recovered a little more of the target energy that required a reversal. It also introduced errors where the original called for amplification. Across four cross-schedule cells, the history estimator passed zero direction, direct reconstruction, or native compressed-input screens. One cell passed the native clean-input screen. The candidate remains experimental.

## Fixed question and controls

[P98](signed-correction-p98.md) found that signed magnitude corrections could reduce native compressed-input errors while damaging clean inputs. Its additive estimator often missed corrections that needed to reverse the frozen model. P99 asks whether the immediately preceding observation of the same physical channel helps choose that direction at a fixed amount of intervention.

All three diagnostic heads use the absolute P98 clean-budget proposal as their common magnitude. Each bin's amount is capped so that applying either sign produces a physically valid magnitude. Thus the squared correction at every paired or clean grid position is exactly equal for all three arms. The four fit clean powers are 81.71–96.59% of the corresponding P98 clean-budget fit powers. Runtime uses only its own input and eligibility. Phase, generator history, fusion policy and the output outside eligible high-frequency bins follow the same frozen P96 endpoint.

* **Current** fits eight current-hop level, frequency, detector and spectral coordinates.
* **History** adds four changes from the preceding hop, capturing local relative level, contrast with neighboring bins, frame level and relative HF level. The first valid observation uses itself as its predecessor. The extra state advances separately on every physical channel, including inactive hops.
* **Repeated** runs the exact history coefficients with the current hop in both input positions. Only the direction estimator sees this repetition. The underlying generator receives its normal causal history in all arms.
* **Reference-informed direction** chooses the best of the two available signs for each bin using the aligned lossless target. This offline direct-grid ceiling uses the same magnitude and clean power as the three model arms.

Each linear estimator fits the relative sign with squared loss weighted by the common correction amount times the absolute target residual. This weight follows the difference in reconstruction cost between the two sign choices. A zero decision margin follows the parent's direction. All twelve diagnostic exports froze before scoring. There were zero generator updates. The two schedules each reuse 640 paired slots and their clean counterparts from 80 recordings, with 512 music and 128 speech draws. They cover 272.27 and 274.50 seconds of unique multiresolution supervision. Hops 89 through the penultimate hop enter supervision. Every history feature precedes or coincides with the scored hop. The largest FFT windows appear only in output evaluation.

Each transfer direction includes 328 slots from 41 music recordings separated from that fit by connected file, decoded PCM, and work aliases. Each recording receives equal weight after averaging its slots, including slots with zero shared bins. The compressed/clean native cross panels contain 24 or 21 recordings. All 176 native cases were rendered, including own-schedule views and 16 previously exposed stereo AAC works. Four cells share two recording panels. These development rechecks provide no new artist, genre, region, speech-transfer or listener coverage.

## What history predicted

The first two percentage columns are the share of required reversal energy assigned the correct sign. The third measures the same quantity where the required correction exceeds the parent in its original direction. These are ratios of recording-averaged target energies. The last columns measure paired magnitude RMS relative to the P97 spectral model. Positive error differences favor P97.

| Fit / origin | Correct reversal, current | Correct reversal, history | Correct amplification, current → history | Direct HF RMS vs P97 | Native HF RMS vs P97 | Native clean HF RMS vs frozen P96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 851 / 12 | 0.51% | 0.74% | 99.42 → 98.47% | +4.867% | +0.551% | +0.449% |
| 851 / 13 | 0.24% | 0.32% | 99.80 → 99.48% | +4.770% | +0.435% | +0.426% |
| 852 / 12 | 0.78% | 2.09% | 99.99 → 99.50% | +0.403% | +0.063% | −0.008% |
| 852 / 13 | <0.01% | 0.01% | 100.00 → 99.82% | +0.562% | +0.073% | +0.004% |

History improves reversal coverage and reduces amplification coverage against **both** the current and repeated arms in every cell. Direct paired RMS improves against both of them in just one cell. The direct clean RMS for the three sign arms is identical for every recording, but reaches 0.00000101–0.00000655 calibrated PCM RMS (−119.9 to −103.7 dBFS), 14.6–876.4% above P97 across the four transfer cells. Even perfect direction cannot change this clean cost under the symmetric budget.

A post-score, threshold-free ranking audit compares genuine reversals with same-direction bins within each recording. Target-energy-weighted mean AUC is 0.457–0.507 with history and 0.433–0.502 with current features. History improves the four means by 0.005–0.038, with two paired 95% intervals above zero. Only 36 and 31 of the 41 sources in the two panels support both classes with positive weight. Undefined recordings remain listed. This distinguishes a modest change in ordering from an estimator that can reliably identify reversals.

## Reconstruction and available headroom

The reference-informed direction at P99's fixed amplitude beats P97 on direct mean paired RMS by 3.30–4.67%. Two of the four recording-bootstrap intervals exclude zero. The learned direction loses to P97 in every cell with all four direct intervals above zero. The recording-level bootstrap uses 2,000 draws at seed 71.

Two follow-up **direct-grid** calculations isolate the cost of making every correction reversible. On the first, use P97's own per-bin correction amount but impose the same symmetric physical cap. Even always following the original direction then raises paired RMS by 0.32–4.70% against P97. This removes legitimate upward range wherever the observed magnitude is too small to admit an equally large downward move. On the second, retain P97's exact original proposal and clip only the *reversed alternative* at the physical limit. Following the original then reproduces P97 exactly. Choosing the lower-error alternative using the compressed input's lossless reference, while retaining P97 on clean input, lowers direct paired RMS by **3.83–6.19%** with exact P97 clean RMS in every cell. All four intervals lie below zero. Reusing the learned history decisions with this second construction still raises paired error by 0.076% and 0.155% on 851, improves it by 0.00074% on 852/12 and yields effectively zero change on 852/13. These post-score bounds use the same exposed recordings.

The complete model plus localized Rust DSP loses paired HF magnitude against P97 on all four native cross cells, with three intervals above zero. Shape-change power and attack RMS rise on 851 and fall on 852. Raw model overlap-add magnitude error rises 0.085–0.723% in all four. On the combined path the multiresolution error, HF spectral convergence, static shape error and envelope error also increase in all four cells. Full-waveform RMS falls by 0.003–0.006%. Source `e57f6134e577` at 851/12 goes from 0.01089365 to 0.01097843 native HF magnitude RMS. Cross native clean HF and full PCM rise together in three cells, with both dropping slightly on 852/12 and both intervals there including zero.

Against untreated compression, the combined system lowers cross-panel HF magnitude RMS 1.54–4.54%, with all four intervals below zero, while shape-change power rises in every cell. Against identity through the same DSP, HF magnitude falls 1.56–3.99% and all four shape-change and attack means fall. On the exposed stereo AAC works, magnitude error rises 0.24–0.31% versus P97 and shape-change and attack means fall in every cell. These comparisons include the previously trained generator and native fusion.

## Numerical correspondence and evidence

The first FP32 export failed its synthetic correspondence check at 851/12, bin 89, where a nearly cancelling correction produced −116.44917 dB versus −116.45018 dB. No transfer or native quality scores were taken with this version. Version 2 uses FP64 head arithmetic through the final log, returns FP32 output and uses the same tolerance, data and selection rules. Both schedules' fit files reproduce byte for byte. All twelve exports pass the multi-hop synthetic tests with reset, inactive frames, and one or two physical channels.

On all 45 native cross-schedule clips and both roles, 540 graph/role/clip replays compare 11,563,560 predicted magnitudes with the independent computation. Three values narrowly exceed the inherited 5e−5 dB absolute plus 1e−6 relative tolerance. All three occur on the same clean frame and bin in the three arms (`852-001-3`, hop 107, bin 89, fit 851/13). The discrepancy is 0.0001831 dB, or 4.36e−14 calibrated single-bin PCM RMS. Tapping the exported graph reproduces the native −132.78404 dB. Both standalone and embedded parent predictions are −83.68359 dB. Native phase and out-of-mask magnitude match exactly throughout the panel. The largest difference in realized absolute correction between history and repeated is 3.38e−9 calibrated single-bin RMS. They choose opposite realized signs on 9,329 eligible bin instances in these replays.

## Paced local CPU screen

The frozen Rust CPU binary replayed the first registered stereo AAC work at each of 44.1 and 48 kHz, for each of the four history endpoints and four matched P97 controls. All 16 runs executed serially on an Apple M5 Max with macOS 27.2.1. The OS granted the requested high QoS and time-constraint scheduling. One run covered 3,535 or 3,839 hops, including 80 startup hops. All output was finite.

| Local measurement | P99 history | P97 spectral |
| --- | ---: | ---: |
| Total measured hops | 29,496 | 29,496 |
| Per-run p99 frontend + ONNX + DSP compute | 1.603–1.628 ms | 1.379–1.431 ms |
| Largest single-hop compute | 1.955 ms | 1.705 ms |
| Compute ≥5 ms / ≥hop period / late paced finishes | 0 / 0 / 0 | 0 / 0 / 0 |
| Calling-thread CPU time per wall time | 45.9–49.3% | 26.0–44.7% |
| Whole-process maximum RSS | 44.1–45.3 MiB | 43.3–44.5 MiB |

The 128-frame deadline is 2.667 ms at 48 kHz and 2.902 ms at 44.1 kHz. The model uses zero future samples. The replay DSP delay is 128 frames. The real-time adapter's separate fixed output delay is 256 frames, or 5.33 and 5.80 ms at those rates. The screen measures paced processing on this host. Host callback delivery, physical output latency and device continuity require separate measurement. Full per-hop times, scheduling outcomes and peak-RSS logs are in `timing/`.

## Decision and reproduction

P99 establishes that one prior hop affects the fitted directions and identifies the physical cost of the symmetric cap. The measured one-sided ceiling supports a narrower next comparison. Retain the exact P97 proposal as one option and learn the difference in paired reconstruction error from switching to the physically bounded reverse option. Compare current-hop features with causal lower-band harmonic evidence and include the repeated-current control. Freeze the selection rule before scoring and retain the full direct, native and clean panels. Listener preference and generalization to newly reserved recordings remain open.

The [model](../../training/models/history_direction.py), [runner](../../training/scripts/run_history_direction.py) and [tests](../../training/tests/test_history_direction.py) define the experiment. Prepare from sealed P98, collect both history banks, fit both schedules, freeze, score both direct panels, then render the native panel using the snapshotted code. Local evidence is in `data/runs/history-direction-p99-20261120-v2/`. It includes the registrations, source-level effects and intervals, all model hashes, the two feasibility audits, the AUC audit, the traced mismatch, and `direction-effects.png`. The original failed export and its log remain under the sibling path without `-v2`. Independent reaggregation reproduces 680 direct and 2,816 native estimates and intervals. The local training suite passes 1,074 tests with 269 warnings.
