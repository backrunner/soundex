# SoundEx restoration research milestone

## What the evidence supports

SoundEx can reconstruct part of the missing high-frequency magnitude structure of compressed music. Its training and native evaluation pipeline can measure that gain against the original recording, distinguish it from DSP-only effects, and locate where a gain is lost between prediction and output. The evidence also identifies a measurable cost on some already-lossless inputs. These are research and engineering results. Listener preference, performance on new recordings with the latest weights, and real-time production acceptance remain open.

| Question | Evidence | Scope |
| --- | --- | --- |
| Is there a measurable restoration signal? | In P88, compared with the untreated compressed input, the four experimental endpoints reduced multiresolution spectral error by 6.61–7.81% and high-frequency spectral convergence error by 3.79–5.21%. Coherent HF waveform error rose by 1.33–2.17%. Against the historical model, all three errors fell. | Sixteen then-unexposed stereo works, three codecs, ten seconds per condition. These gains include the training of the frozen parents. [P88 comparator table](studies/raw-hf-shape-p88.md#comparators-and-the-cost-of-adding-energy) |
| Did changing the training objective itself contribute? | Against matched trained controls on that panel, P88 reduced the independent HF shape error by 0.049–0.113% in all four comparisons. Paired recording intervals were below zero for shape in all four. Temporal shape and coherent fidelity regressed. | Four comparisons share sixteen works. A training effect on a specific target can coexist with adverse changes elsewhere. [P88 native results](studies/raw-hf-shape-p88.md#native-stereo-results-on-previously-unexposed-works) |
| Can we locate where the output loses a gain? | In P94, raw model output improved magnitude, within-band shape changes and attacks in 8/8 development cells against the matched P92 control. After native magnitude fusion, only 1/8 improved shape changes and 3/8 improved attacks. Frozen contribution swaps in P95 attributed 100.2–102.2% of the signed shape-change shift to the retained side. Other terms partly offset it. | Seventy-four distinct development recordings across eighty paired slots. Model, optimizer and graph reproduction controls plus native stage replays anchor the attribution. [P94 stage replays](studies/hf-output-p94.md), [P95 component study](studies/crossover-attribution-p95.md) |
| Can an intervention recover the lost gain? | With the same P94 graph, localized native HF magnitude substitution reduced paired magnitude error by 0.555–0.786%, shape-change error power by 0.812–2.760%, and attack RMS by 0.410–0.908%. Mean clean HF magnitude error rose by 0.00784–0.22071%. | Each paired direction held across eight dependent development cells. All eight clean cells failed the preservation criterion. Sixteen exposed stereo AAC works supply a recheck. [P95 localized policy comparison](studies/crossover-attribution-p95.md#localized-native-controls) |

## What the next training comparison established

P96 tested direct clean-original supervision with the same localized policy in both training arms. All eight trajectories finished their matched 32-step continuation. Adding the clean loss reduced both native clean errors in 8/8 development cells. All three compressed-input error means increased slightly in those same matched comparisons. The high-frequency magnitude cost was 0.00018–0.00060%, and only three of the eight recording intervals lay entirely above zero. Against frozen P94 under its previous fusion policy, the combined candidate passed 8/8 compressed-input cells and 0/8 clean cells. This puts a measured limit on the claim that extra clean supervision addresses the P95 tradeoff. [P96 endpoints, native results and uncertainty](studies/localized-fidelity-p96.md)

P100 showed that the location of a correction and the action taken there can be evaluated separately. On the recording-separated development transfers, a learned selector beat random selection at matched intervention power in all four comparisons. At the exact same selected bins, actively reversing the magnitude correction increased native within-band shape-change error in all four comparisons against retaining the observed magnitude. The harmonic branch passed zero of four native compressed-input screens. This narrows the next training question to the benefit available after synthesis. [P100 matched-action and native evidence](studies/reversal-benefit-p100.md)

## What qualifies a future model milestone

P101 provides a measured target for the next trained comparison. Choosing
among following, observing and reversing per native bin with the lossless
reference improves final HF magnitude, shape changes and attacks in all four
development cells. Reversal contributes 0.309–0.422% lower final HF magnitude
RMS beyond the best per-bin follow/observe choice. Coarse four-patch decisions
recover little of this opportunity. The supervised selection uses the original
reference, and the short exposed stereo rechecks retain a coherent-error
tradeoff. [P101 achievable native benefit](studies/rendered-patch-p101.md)

P102 completed that matched training comparison. All eight causal heads finished
16 passes. Enabling reversal increased native HF magnitude error by 0.0167–0.0721%
against the independently trained two-action predictor and worsened shape changes
and attacks in each cell. Using the reference to filter the very same learned
locations lowered all three errors on the compressed development panels. The
filtered clean PCM means still rose. These results locate a training failure and
quantify the benefit available from better decisions. [P102 training and native controls](studies/causal-bin-actions-p102.md)

P103 completed the causal supervision test with 5,560 isolated native reversals.
All eight fits selected observation at every proposed reversal under the clean
calibration rule. A reference-assisted subset still improved compressed HF error
power across all four calibration cells. At equal numbers of near-equal-power
edits, the recording intervals gave no consistent HF advantage for the learned
Rust-supervised ranker over direct supervision. This establishes a reproducible
method for separating the effect of *where* a model intervenes from *how often*
it intervenes, with a measured limit for this predictor. [P103 matched native ranking](studies/rendered-veto-p103.md#ranking-with-the-same-number-and-strength-of-edits)

P104 measured 3,497 matched three-way decisions on fit works. The option to
observe both bins lowered native compressed magnitude error beyond a forced
choice guided by the original in all four comparisons. The trained pairwise
predictor lost to its matched per-bin control on mean HF magnitude in all
four. Separate work folds and two native decision swaps distinguish missed
useful edits from selecting the worse bin. The measured gains concern sparse
interventions. Their perceptual relevance remains untested. [P104 fit-work results](studies/pair-choices-p104.md)

P105 tested the two decisions separately with equal 18-coefficient heads.
Direct editable-bin magnitude improved in four comparisons, while the final
native magnitude improved in one against P104. The calibrated policies all
selected observation. Under the same reference-assisted activity rule, a
random member recovered 56.7–57.5% of the sampled reference-assisted HF
magnitude opportunity, and the learned ranker's four intervals against random
included zero. [P105 calibration, synthesis and random-side controls](studies/separate-pair-decisions-p105.md)

P106 verified a causal link between one frame's spectral edit and the next
frame's overlap state in Rust. The extra state yielded no qualifying learned
ranker in four fixed-budget comparisons. A separate work-removal analysis found
that one training work contributed a median 77.6% of the weighted squared
ranking target. Omitting it changed a median 27.0% of active selections on
other works. This identifies a concrete training-stability question for a
matched objective comparison. [P106 native outcomes and training influence](studies/pre-edit-synthesis-p106.md)

Evaluate the frozen trained candidate and matched control through the same Rust stream against the aligned lossless reference, untreated compression and identity DSP. Keep compressed and clean outcomes separate and retain every adverse recording. Advance a joint candidate to a prospectively reserved source-disjoint evaluation only after it meets its registered development criteria. Use physical stereo and a balanced codec panel, then collect blinded human ratings with hidden references and shared trial gain. Report compute, per-hop deadline misses and fixed buffering on the intended deployment configuration. A listening pack, a passing waveform comparison and a complete training budget each answer different questions.
