# P94 original-reference high-frequency magnitude and shape movement on output PCM

The joint P94 objective reduces final high-frequency magnitude RMS in all eight paired TRAIN comparisons versus the exact P92 control. Only one of eight comparisons improves all three registered measures. Within-band shape-change power falls in one cell and rises in seven. All eight raw OLA cells improve the three mean directions before the output pipeline. The stereo AAC rechecks retain the final magnitude advantage and temporal shape cost.

## Objective and matched controls

[P93](editable-change-p93.md) found a magnitude cost alongside lower temporal shape error. Its separate first-update study reproduced this tradeoff after it added final-PCM shape supervision to the complete P92 objective. P94 tests whether explicit calibration to the original magnitude on final PCM offsets that cost. [P67](fused-phase-p67.md) and [P75](realized-supervision-p75.md) already established direct, raw and fused magnitude supervision. P94 adds the independent panel's absolute HF magnitude error at its analysis sizes, alongside the exact within-band shape movement measured by that panel. The original supervision stays active.

All four arms keep the common direct/raw/fused loss, the P92 half-weight raw static auxiliary and the complete long-window absolute level-change loss. The additional terms form a two-by-two factorial. The magnitude-only and shape-only arms identify individual effects. The joint arm is the primary. The control repeats the complete [P92 long absolute objective](window-factorial-p92.md).

The target is the original aligned lossless PCM. The two auxiliary losses reanalyze the output of the differentiable magnitude and phase crossover, overlap-add, activity gating and limiter. Each physical channel uses the same periodic Hann analysis and one-sided spectral scaling as protocol v2. Complete windows at 512, 2048 and 8192 samples use quarter-window hops. All bin centers at or above 8 kHz participate. The magnitude objective sums squared absolute errors across bins and takes the RMS over frames at each resolution, then averages the three RMS values. Shape movement represents the signed difference of each pair's unit magnitude vectors, scaled by the midpoint of their band norms. Subtracting the original's movement gives the RMS of the within-band shape component. The shape movement loss takes the square root after pooling shape error powers across resolutions. The training analysis adds no deployment lookahead.

Each term is calibrated on all 32 four-batch training groups at both frozen P74 parents for each schedule. Its median group gradient norm is matched to P92's weighted envelope gradient norm on those groups. Coefficients are fixed across the single and joint arms. Adding both terms can change the total gradient size. The resulting effects describe this prospective scale rule. The four matched arms have 216,802 model parameters and share the exact history, crop order and persistent Adam state. Each runs 32 updates. This is an early-optimization comparison.

| Schedule | P92 envelope | Additional magnitude | Additional shape movement |
| --- | ---: | ---: | ---: |
| 851 | 31.73370 | 3.26560 | 2.15780 |
| 852 | 8.38968 | 1.16959 | 1.56151 |

## Audio and decision

The training banks use 640 paired channel-view crops per schedule from 80 recordings, including 512 music and 128 speech crops and parallel clean roles. Unique multiresolution supervision after overlap and warmup covers 272.27 seconds on 851 and 274.50 seconds on 852. The original input features reproduce the sealed P88 files. The six evaluation reservations and their connected-work inventory remain excluded.

The native review uses the 80 registered first/last TRAIN slots and their clean counterparts. They represent 74 distinct recordings. Each schedule has 40 own-schedule sources and another 24 (851) or 21 (852) music sources outside that continuation's work aliases. Prior training can have used those recordings. The 16 stereo AAC works are exposed rechecks. The independent panel includes absolute magnitude and dynamic errors, per-band shape and convergence, coherent waveform and low-band checks. Treatment power measures the squared PCM change above 8 kHz from aligned untreated audio. The original reference remains unmodified even at peaks above the deployment limiter.

The registered primary requires final magnitude RMS no higher than P92 and both lower shape-change power and lower attack RMS against P92 in each of eight paired TRAIN cells. All sources must have defined scores. Attribution uses separate simple effects and recording-paired interaction estimates, with 2,000 bootstrap draws at seed 71. The decision uses the registered directions of recording means. Intervals, clip-level counterexamples, treatment strength, clean behavior and exposed AAC scores are reported independently of the gate.

## Numerical checks

At 44.1 and 48 kHz, both losses match independent NumPy waveform analysis. Exact original and silent matches have zero loss and zero gradient. Ordinary and weak inputs pass directional finite differences. All 320 raw and native starting-parent path checks pass the existing peak and RMS proxy bounds. Maximum raw or native PCM differences are 5.72e-6 peak and 9.92e-7 RMS. Maximum differences between proxy and independent native scores are 5.92e-8 PCM RMS for magnitude and 2.01e-8 for shape movement. Both scores agree to 1.74e-17 when given the exact same Rust waveform. The parameter-gradient identity with the previous final-output shape diagnostic holds on all 128 groups. The magnitude and shape gradients have negative cosine on 31 of 64 groups on 851 and 51 of 64 groups on 852. The medians are +0.130 and −0.891, respectively.


## Gradient and optimizer attribution

The absolute magnitude power separates exactly into squared band-norm difference and the gain-weighted distance between unit spectra. Differentiating both contributions to the RMS reproduces the full magnitude gradient. Across the two schedules respectively, the median band-norm fraction of squared magnitude error is 5.08% and 10.43%. The static pattern contribution gives the larger negative dot product with the temporal shape term in 54 of the 82 conflicting groups. The level contribution gives the larger negative dot product in the remaining 28. This identifies which part of the static objective conflicts at the frozen parents.

The two calibrated auxiliaries alone give positive descent dot products for both objectives on 41 of 64 groups on 851 and 23 of 64 groups on 852. The ratio of magnitude to movement coefficient needed for simultaneous strict local descent has disjoint per-group bounds within each schedule. On 851 one group requires a ratio above 2.704 and another requires a ratio below 0.6045. On 852 the analogous bounds are above 4.680 and below 0.3921. The directional calculation excludes the common objective, P92 envelope term and Adam moments.

On the first actual update, incremental magnitude-only and shape-only parameter displacements relative to P92 have cosines between −0.451 and −0.169. The residual between the joint increment and the sum of the two single increments is 60.0–70.8% of the joint increment's norm. Matching frozen gradient norms therefore leaves different finite updates under the persistent optimizer.


## Training and final PCM results

All 16 trajectories complete 32 updates, totaling 512 persistent Adam updates. All four P92 controls reproduce every model tensor, optimizer tensor, step record and exported ONNX byte. The review freezes 64 distinct graph hashes across current and retained arms. Each new graph has 216,802 parameters and occupies 1,009,851 bytes. At step 32, the direction cosines of the two single-term parameter increments versus P92 range from −0.805 to −0.288, and the joint-minus-additive residual is 2.89–3.65% of the joint increment's norm. Every arm at a given parent/schedule has the same count of clipped updates, between one and three. Recorded first steps reproduce exactly.

The review adds 1,500 paired/clean model paths with bit-identical normal and traced Rust PCM and 192 normal stereo AAC outputs. The complete evidence includes 17,480 case/stage rows and all retained controls. On the 1,280 endpoint proxy checks, the largest sample difference is 5.84e-6 peak and 9.83e-7 RMS. The largest proxy discrepancies from native risk are 5.37e-8 PCM RMS for magnitude and 1.37e-8 for shape movement. An independent calculation verifies 5,472 recording-paired contrasts or interactions and their bootstrap intervals. Its first attempt hit 2.22e-16 of floating-point cancellation when adding two large baselines before subtraction. The retained second audit forms the simple paired differences first and verifies the existing scores and decision.

| Added objective | Final HF magnitude improves | Final shape-change improves | Final attack improves | All three directions |
| --- | ---: | ---: | ---: | ---: |
| Magnitude | 8/8 | 0/8 | 0/8 | 0/8 |
| Shape movement | 0/8 | 8/8 | 8/8 | 0/8 |
| Joint | 8/8 | 1/8 | 3/8 | 1/8 |

The joint contrast versus P92 lowers magnitude RMS by 0.00056–0.00440% (three intervals below zero). It changes shape-change power by −0.00069% to +0.00212% (six intervals above zero, none below), and attack RMS by −0.00071% to +0.00026% (one interval below zero, three above). The final mean absolute magnitude changes span −6.57e-8 to −1.00e-8 PCM RMS. Removing one recording reverses that favorable mean in one cell. One shape-change direction and two attack directions can also reverse under a leave-one-recording-out check. Every original and sensitivity score remains in the evidence.

Compared with magnitude-only, the joint arm improves shape movement and attack in every cell while losing some magnitude benefit in every cell. Compared with shape-only, it improves magnitude in every cell while increasing shape-change and attack in every cell. The joint versus P92 effect is approximately additive on the measured final scores. For instance, the magnitude interaction term spans −5.66e-10 to −1.03e-10 PCM RMS across eight cells. The opposing magnitudes and temporal effects of the two added terms account for most of the outcome at this budget.

| Schedule / parent | Subset | Magnitude RMS | Shape-change power | Attack RMS | Registered conditions met |
| --- | --- | ---: | ---: | ---: | ---: |
| 851 / 12 | Own | -0.00173% | +0.00038% | +0.00011% | 1/3 |
| 851 / 12 | Cross | -0.00440% | +0.00212% | +0.00018% | 1/3 |
| 851 / 13 | Own | -0.00077% | +0.00022% | +0.00013% | 1/3 |
| 851 / 13 | Cross | -0.00230% | +0.00091% | +0.00026% | 1/3 |
| 852 / 12 | Own | -0.00172% | +0.00091% | -0.00010% | 2/3 |
| 852 / 12 | Cross | -0.00094% | +0.00022% | +0.00008% | 1/3 |
| 852 / 13 | Own | -0.00078% | -0.00069% | -0.00071% | 3/3 |
| 852 / 13 | Cross | -0.00056% | +0.00012% | -0.00004% | 2/3 |

The 512, 2048 and 8192-point within-band shape-change powers each improve in one of eight joint final-output cells. Native static magnitude attribution reproduces the protocol magnitude RMS independently. It shows lower within-frame pattern error power in all eight joint cells and lower band-level error power in three. Pattern power decreases by 0.00091–0.01543%. The greater magnitude fidelity therefore includes finer frequency distribution within each time frame. Temporal shape movement remains a distinct error.

HF treatment power relative to untreated compression rises in seven of eight paired TRAIN cells by up to 0.04554%, with six intervals above zero. It increases by 0.03627–0.30012% on the four exposed stereo cells, with all four intervals above zero. On already-lossless TRAIN inputs the joint model raises magnitude, shape-change and attack errors in all eight cell means versus P92, with seven, five and six corresponding intervals above zero.

### Exposed stereo AAC and individual recordings

Relative to P92 all four AAC joint means have lower spectral convergence, multiresolution error, and calibrated magnitude RMS. Magnitude RMS falls 0.00082–0.00457% and all four intervals are below zero. Shape-change power rises 0.00026–0.00161% and three intervals are above zero. Attack means decline in all four, with all intervals spanning zero. Coherent HF waveform RMS increases 0.00023–0.00171%.

| AAC comparator | HF magnitude RMS | Multiresolution spectral error | HF coherent waveform RMS |
| --- | ---: | ---: | ---: |
| Frozen P74 parent | +0.332% to +0.773% | +0.205% to +0.719% | -0.420% to -0.279% |
| Original matched joint continuation | -0.038% to -0.021% | -0.038% to -0.019% | +0.010% to +0.020% |
| Historical legacy | -2.051% to -1.268% | -2.540% to -1.688% | -1.054% to -0.737% |
| Untreated compressed input | -3.631% to -2.862% | -5.236% to -4.408% | +0.426% to +0.748% |
| Identity model through Rust DSP | -3.271% to -2.498% | -4.800% to -3.968% | +0.463% to +0.785% |

On cross-schedule recording `4ea23cb67ab5` at 851/12, calibrated final attack RMS rises from 0.000943007 to 0.000943081. In the sole passing aggregate cell, 852/13 own-schedule TRAIN, `174a0beb4171` increases magnitude error from 0.004872589 to 0.004873051 PCM RMS. The weakest HF reference, `a602820c9a8c` at −163.93 dBFS, increases static shape error from 0.835618 to 0.835694 and calibrated magnitude error from 7.00570e-7 to 7.00647e-7. These counterexamples cover aggregate failure, a favorable aggregate with an adverse source, and a weak relative denominator. The training and exposed panels leave unseen-work generalization, audibility and real-time qualification open.

## Where the raw gain changes

The joint arm has lower mean raw OLA magnitude, shape-change power and attack RMS in all eight paired TRAIN cells. It also raises raw envelope-change error in all eight. The post-screen stage audit reruns the locked joint and P92 graphs on 500 paired model/input paths. The raw and final PCM reproduce bit for bit. Independently rescored endpoint means and intervals agree with the main review.

| Rust shadow stage | Magnitude RMS improves | Shape-change power improves | Attack RMS improves |
| --- | ---: | ---: | ---: |
| Raw prediction OLA | 8/8 | 8/8 | 8/8 |
| Activity-selected OLA | 8/8 | 8/8 | 8/8 |
| Magnitude crossover OLA | 8/8 | 1/8 | 3/8 |
| Phase crossover OLA | 8/8 | 1/8 | 4/8 |
| Limited wet waveform | 8/8 | 1/8 | 3/8 |
| Normal Rust output | 8/8 | 1/8 | 3/8 |

The difference between joint and P92 shifts adversely at the magnitude-crossover stage in all eight cells for both shape-change power and attack. The paired transition intervals lie above zero in seven of eight for shape and eight of eight for attack. The shifts span +9.31e-11 to +3.17e-10 PCM squared for shape-change power and +3.42e-9 to +1.29e-8 PCM RMS for attack. At that same stage the change in the model contrast for envelope-change RMS favors the joint arm in all eight means. Phase crossover partly restores the attack advantage in one cell. Wet limiting leaves three favorable attack means. These observations use the deployed order and the same input-derived fusion for both models. A different fusion policy could change the entire chain and would need its own native comparison.

## Status and reproduction

The joint arm fails the prospective TRAIN screen. It improves all three absolute metrics together in one own-schedule cell and zero cross-schedule cells. Preserve all frozen weights and each recording result. A focused next experiment can attribute the magnitude-crossover transition by retained and synthesized bin contributions and their overlap-add interaction. Test any subsequent synthesis-aware target on normal Rust output against P94 and P92 under a fixed crossover policy, retaining the clean and energy controls. The P93 editable-bin study gives the prior control for supervision before overlap-add. The historical P37 boundary ablations give controls for policy changes. The present evidence supports investigating the crossover transition while keeping all weights experimental.

The [loss implementation](../../training/models/hf_output_objective.py), [runner](../../training/scripts/run_hf_output.py), [review](../../training/scripts/review_hf_output.py), and [numerical regression tests](../../training/tests/test_hf_output_objective.py) are in the repository. Use the runner to prepare a new directory with the sealed P93 run and evidence. Run preflight and both calibrations from the snapshot, then both train jobs, freeze and review. The training and scoring evidence is local in `data/runs/hf-output-p94-20261120/`. Independent reaggregation, the corrected audit, static error attribution, actual optimizer movement and recorded stage transitions are in `data/runs/hf-output-p94-report-20261120/`. The complete training suite passed 1,056 tests with 269 warnings.

