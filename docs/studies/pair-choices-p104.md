# When should a spectral reversal be skipped?

P104 measured three alternatives on the same audio through Rust: keep both observed magnitudes, reverse the correction at one frequency bin, or reverse it at the other. With the lossless original available for selection, allowing all three choices improved on both observing all pairs and forcing a reversal in every pair. All four training-panel comparisons passed the registered feasibility screen. A causal predictor trained to compare the two edits passed zero of four work-separated learning screens. It increased mean native high-frequency (HF) magnitude error in every cell against both the matched per-bin predictor and observing all pairs. [P103 matched-ranking result](rendered-veto-p103.md#ranking-with-the-same-number-and-strength-of-edits)

## Sources, interventions and training

We used only the P103 fit excerpts. Each schedule contributes 64 music and 16 speech excerpts. Across schedules there are 55 distinct recordings in 46 connected works. Schedules 851 and 852 contain 42 and 39 recordings respectively, with 35.349 and 36.426 seconds of unique aligned target audio after warmup and overlap removal. The fit material spans 44.1/48 kHz, AAC, MP3, Vorbis and mono, left, right, mid and side views. These single-channel views do not measure stereo interaction. Both schedules lack labeled jazz and include recordings of unknown region. The reservation inventory and P102/P103 source exclusions were checked before scoring. P103 calibration works, previous development panels and fresh test recordings remained outside P104. The frozen upstream models have seen these fit sources. [Source isolation and coverage](rendered-veto-p103.md#paired-training-and-calibration)

Starting with the frozen P102 three-action model, we observed at every proposed reversal and kept all its other decisions and phase. We formed disjoint pairs of potential reversals in the same native hop, channel and frequency band (8–12, 12–16 or ≥16 kHz), with at most a 5% difference in calibrated one-sided edit power. We sampled at most two pairs in each of four edit-power quartiles per excerpt and role. Each alternative was rendered alone against the same starting output, with 166 scored hops and the known 128-sample alignment to the original. The target on compressed input was the reduction in HF magnitude-error power averaged across 512-, 2,048- and 8,192-sample windows. On clean input it also included the reduction in full PCM error power. A strictly positive predicted benefit permits an edit. Ties with observing retain the observation. For evaluation we rendered each policy's selected edits *together* on the full excerpt. [Registered study and implementation](../../training/scripts/audit_pair_choices.py)

| Schedule / frozen P97 origin | Compressed pairs sampled / available | Clean pairs sampled / available | Sampled compressed pairs with 0 / 1 / 2 helpful edits |
| --- | ---: | ---: | ---: |
| 851 / 12 | 491 / 9,549 | 322 / 6,625 | 164 / 220 / 107 |
| 851 / 13 | 491 / 7,432 | 339 / 8,523 | 165 / 217 / 109 |
| 852 / 12 | 524 / 10,304 | 403 / 9,665 | 179 / 229 / 116 |
| 852 / 13 | 523 / 12,783 | 404 / 11,277 | 173 / 237 / 113 |

Across the four cells there were 2,029 compressed and 1,468 clean triples, or 6,994 one-bin intervention renders in addition to the common observation controls. Of 640 excerpt/origin/role combinations, 185 had no matchable pair. These remain in the reported means as ties. The sampled counts describe a strength-stratified diagnostic, and the cells share audio and upstream weights.

Both learned arms assign a scalar benefit to each member from the same 17 causal input and frozen-model features. Each can observe both. The control fits the two measured benefits by weighted ridge regression. The candidate adds half the weighted squared residual of the **difference** between the two benefits. The arms share standardization, target scale, regularization (0.01), examples and inference rule. We made four folds by connected work across schedules, fit the two heads on the other three folds, and scored each work once per origin. This yielded 32 exact linear solves (482–799 training pairs per solve) and zero generator updates. Training gives the represented works and their excerpts equal mass within corpus and role, with within-excerpt inverse sampling weights. Music/speech weights are 4:1 and clean/paired roles equally weighted where both exist. All usable speech pairs in each cell came from one connected work. Holding it out removed speech from that fold's training and the available mass was renormalized as registered. This design cannot estimate transfer across speech works. [Action, sampling and objective tests](../../training/tests/test_pair_choices.py)

## What the original reference could recover

The selector with reference access chose the lower-cost member when forced to act. When allowed to abstain, it chose that member only if its isolated cost was below observing both. Clean roles used their own original-assisted choices. The gate required the optional selector to beat *both* alternatives on jointly rendered compressed HF magnitude RMS with a recording-bootstrap upper bound below zero, preserve compressed shape changes and attacks, and preserve both clean error means versus observing both.

| Schedule / origin | Native HF magnitude vs observing both [95% interval] | Additional HF change vs best forced reversal | Shape-change power vs observing both | Attack RMS vs observing both |
| --- | ---: | ---: | ---: | ---: |
| 851 / 12 | −0.001159% [−0.002059, −0.000537]% | −0.000257% | −0.001793% | −0.000446% |
| 851 / 13 | −0.001029% [−0.001564, −0.000561]% | −0.000530% | −0.001631% | −0.000874% |
| 852 / 12 | −0.001607% [−0.003561, −0.000414]% | −0.000415% | −0.004668% | −0.001900% |
| 852 / 13 | −0.001137% [−0.001961, −0.000472]% | −0.000388% | −0.000586% | −0.000760% |

All four incremental HF intervals against best forced reversal also lay below zero. Clean HF magnitude and full PCM means fell in every cell, with the clean PCM interval crossing zero at 851 / 13. On compressed input, the absolute HF magnitude reduction against observing both was 2.16–4.85 × 10⁻⁸ PCM RMS. These effects cover sparse sampled edits, with no measured audible benefit. Reference access, independent clean choices and selecting on isolated costs make this an offline feasibility measurement. Interactions mean a set of individually best decisions need not maximize joint benefit.

## What the learned predictors recovered

| Schedule / origin | Edits accepted, pair / per-bin control | Native paired HF magnitude change vs control [95% interval] | Native paired HF change vs observing both |
| --- | ---: | ---: | ---: |
| 851 / 12 | 273 / 257 | +0.000113% [+0.000037, +0.000206]% | +0.000158% |
| 851 / 13 | 213 / 222 | +0.000027% [−0.000159, +0.000267]% | +0.000183% |
| 852 / 12 | 291 / 285 | +0.000028% [−0.000107, +0.000215]% | +0.000265% |
| 852 / 13 | 261 / 245 | +0.000178% [−0.000043, +0.000592]% | +0.000201% |

The percentages scale paired recording-mean differences by the comparator mean. The 95% intervals use 2,000 paired recording resamples (seed 71), conditional on the frozen out-of-fold fits. They do not account for refitting, multiplicity or artist-level sampling. Shape-change and attack means against observing both increased together in three cells. On clean material the pair objective lowered the HF magnitude mean relative to the per-bin objective in every cell, with a higher full PCM mean at 852 / 13. These directions reinforce the need for both clean measures. On recording `c3924f64fdf2` at 852 / 13, mean paired HF magnitude RMS was 0.031850454 with observation or per-bin supervision, 0.031850690 with the pair objective and 0.031850205 with reference-assisted selection. Every source difference and all undefined relative metrics are retained.

## Which decision lost the benefit?

For each pair we measured how much original-assisted isolated utility the trained choice missed. The categories below partition that difference exactly before joint synthesis. We summed within excerpt, averaged within recording, then computed the share of total lost utility. A large share can come from a small number of high-impact decisions.

| Schedule / origin | Missed a useful edit | Acted when neither helped | Acted but chose the worse member when a useful edit existed |
| --- | ---: | ---: | ---: |
| 851 / 12 | 85.15% | 7.10% | 7.75% |
| 851 / 13 | 86.31% | 6.72% | 6.97% |
| 852 / 12 | 90.14% | 2.51% | 7.35% |
| 852 / 13 | 38.06% | 8.42% | 53.52% |

A separate post-score test exchanged one decision at a time and measured the joint Rust output again. Giving the model the correct **member** while preserving its decision on **whether to act** reduced HF magnitude error against the learned policy in every cell, with all four paired intervals below zero. Against observing both, this hybrid improved the magnitude mean in every cell, with an interval below zero only at 852 / 13. Giving it the correct decision on whether to act while keeping its preferred member improved the magnitude mean against observation in three cells. The fourth, 852 / 13, still had higher magnitude, shape-change and attack error. The two hybrid policies' HF intervals against each other all cross zero. Source-resampled native RMS and sums of isolated error power describe different effects.

The next training comparison should model the benefit of acting and the choice of member separately. One target is the larger of the two signed native gains over observation, which remains negative when both edits are harmful. The other is the signed native gain difference between members. Test this against the present shared scalar predictor with the same causal features and matched parameter budget. Retain the original clean cost and calibrate the decision to act on separate works. Judge both isolated decision errors and jointly rendered output on work-disjoint folds, retaining the 852 / 13 ranking counterexample and reporting speech folds with and without eligible training pairs. The current comparison supports testing that change at head scale. Wider generator training and fresh evaluation material require a successful learned result.


## Direct prediction, synthesis and verification

The pair-trained head's direct editable-bin magnitude RMS change against the per-bin control was +0.000194%, −0.000100%, +0.000057% and +0.000263% in table order. Raw overlap-add magnitude changes were +0.000100%, −0.000040%, +0.000024% and +0.000413%. After full DSP all four changes were adverse. The reference-assisted optional choices lowered raw and final HF magnitude means in all four. Against untreated compression the frozen path observing all proposed reversals still lowered HF magnitude RMS by 3.62–5.12% and raised within-band shape-change power by 2.02–2.49%. Against identity replay through DSP it lowered HF magnitude RMS by 3.66–4.60%. These whole-path differences predate the learned P104 decisions. Against frozen P97 the observation path's HF magnitude changed by −0.0428% to +0.0467%.

The first supplemental command requested stage traces and modified fusion in a single native call. The executable rejected that combination before returning a measurement. We retained its registration and error log, traced raw overlap-add under native unmodified fusion, and separately rendered the fixed policy on the identical spectrum tape. Each observation tape reproduced the actual frozen P102 same-mask waveform sample for sample. The supplemental native paths reproduced all primary protocol-v2 native score fields on all 640 roles. Independent recalculation verified both registered gates, all out-of-fold actions and 216 recording-mean metric differences and intervals. The Python training suite passed 1,098 tests. This study used offline sparse sampling and tape playback. It produced no deployment graph, timing measurement, blind listening result or source-independent quality estimate.

Local evidence is in `data/runs/pair-choices-p104-20261121/`. `registration.json` and `source/` pin the procedure and inputs. `cases/` contains every sampled bin, fit feature, original direct gain, isolated cost and joint score. `fits.json` and `frozen.json` pin both arms and training works per fold. `assessment.json` and `verified.json` record decisions, every adverse recording and isolated regret. `decision-swaps/` contains both counterfactual combinations. `stages/` and `stages.log` retain the invalid tracing attempt, and `stages-v2/` holds the completed measurements. `effects.png` plots absolute native differences and the error breakdown. `evidence-complete.json` identifies the checked artifacts.
