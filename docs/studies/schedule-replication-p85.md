# P85 crop schedule replication on reserved stereo recordings

## Design and budget

[P84](continuation-factorial-p84.md) measured better within-band dynamics and HF PCM for one fresh schedule against repetition, with unresolved native MR/HF SC intervals. That experiment reused 16 short music recordings and four speech recordings for transfer. P85 holds the canonical final-readout step, joint objective, learning rate, optimizer history and DSP policy fixed. It crosses two independently drawn TRAIN schedules with the two frozen P74 magnitude-observation parents. This avoids a new architecture factor. Each of the eight continuation trajectories receives exactly 32 Adam updates with four paired/identity batches per update. No intermediate endpoint enters selection. The other P74 observation architecture is outside this study.

Both P74 parents completed 16,384 original updates. In seed 12 the mean pre-update objective was 0.431484 over the first 1,024 updates, 0.407507 in the penultimate block of 1,024, and 0.409875 in the final block. Seed 13 had 0.431019, 0.406924 and 0.409094 respectively. These are sampled training means. They support a bounded continuation probe from a mature checkpoint without establishing convergence. P85 doubles P84's target unique exposure by using 16 batches per pass instead of eight. Eight passes give 32 updates. The inherited first-moment coefficient falls to 0.03434; the second-moment coefficient remains 0.96849. This is a fixed-budget test of a sampling policy.

Each schedule samples 64 music and 16 speech recordings. Within a recording, the base manifest row is sampled using its sampling weight. Slots match exact recording, codec setting, sample rate, channel view, gain and window length. Base rows need at least three full input windows plus 1,024 samples to permit alternative times. This restricts short-source coverage. The repeated arm cycles the original 16 batches. The fresh arm chooses eight distinct physical starts per recording, excluding every original input including warmup, using the P84 separation rule. Overlap between fresh windows is counted once. Every trajectory sees 640 compressed crops and 640 corresponding clean identity roles. The 80:20 music/speech sampling mix stays fixed.

| Schedule and arm | Unique MR supervision (s) | Overlap with P74 supervision (s) | Beyond P74 supervision (s) |
| --- | ---: | ---: | ---: |
| 851 repeated | 36.627 | 28.458 | 8.169 |
| 851 fresh | 272.266 | 207.462 | 64.804 |
| 852 repeated | 37.018 | 30.064 | 6.954 |
| 852 fresh | 274.496 | 224.235 | 50.262 |

The independent RNG draws share 35 training recordings and 18.962 seconds of fresh physical supervision. All arms start from their own parent's original Adam state. The schedules do not provide independent test panels. An independent metadata check verified all 640 matched slots per schedule, full-input exclusion and eight distinct starts per recording. The extracted shared scheduling helper also reproduced the complete frozen P84 schedule exactly. Every matched exposure contrast changes content and unique duration together.

## Prospective music panel and controls

Before any optimizer updates, the approved catalog was screened against 20 retained processed manifests and run-specific or archived catalogs using file hashes, decoded PCM hashes and connected work aliases. Sixty-eight works passed source and publisher checks. The fixed rare-genre/hash rule with caps of three per author and genre selected 12 stereo recordings across six author labels. Three recordings each have rock, ambient, electronic and unlabeled catalog entries. Region is unknown throughout. Shared artists and missing genres limit generalization. A second audit built connected components across those histories and 18 other local catalog inventories. All twelve chosen works remained distinct, with zero components connected to a historical source. The run-local `evaluation-catalog.jsonl` reserves the works for future experiments. The original music, publisher evidence and checksum-verified pairs remain local.

The long-form panel uses one ten-second scored excerpt per source with two seconds of real prelude. Alternating source indices select the 25% position at 44.1 kHz or the 65% position at 48 kHz. All three lossy codecs and clean identity use the same simultaneous physical channels and source position. This gives 12 recordings and 120 unique scored source seconds. The 36 compressed cases and 12 clean cases have zero measured residual offset in both channels. The second prepared excerpt per source was excluded from this frozen panel before scoring. Untreated input is compared directly with the original reference. Model outputs include the fixed 128-sample diagnostic OLA delay before alignment.

All eight ONNX endpoints must freeze before scoring. Each is compared with its schedule- and seed-matched control, its frozen parent, untreated input, legacy, and identity through actual DSP. The primary contrast uses native MR and HF SC on compressed music with equal recording weight. The [strict v2 protocol](../evaluation-protocol.md) retains shape, envelope, within-band dynamics, coherent and calibrated absolute errors, individual FFT resolutions and physical stereo. Intervals use 2,000 recording-cluster bootstrap samples and seed 71. Report all four schedule/parent combinations and adverse recordings. Corroboration on a repeated test panel, numerical reproducibility, perceptual relevance and production qualification answer separate questions.

The fixed MP3 subset additionally measures pre-DSP raw OLA using the actual model predictions from Rust. Historical long-form metrics and v2 metrics with overlapping names are preserved separately. The frozen short P84 transfer crops provide a separate development recheck for music, speech and clean identity. This study supplies no listener ratings or new callback/deadline evidence.

## Validation controls

The complete eight-endpoint barrier verifies the graph/checkpoint digests, finite model parameters and Adam moments, and a 32-step advance for each parameter. Ten of the 256 actual updates exceeded the common gradient clipping norm of five. The first and last four-step sampled objectives decrease in both repeated arms at both origins, while they decrease on fresh schedule 851 and increase on fresh schedule 852. The sampled fresh windows change across passes, so these differences do not measure convergence.

A supplementary replay of the first registered MP3 case used all twelve frozen graphs. Enabling and disabling native trace collection gave byte-identical stereo PCM for every graph. This checks repeatability on the specified case and machine. The recording-bootstrap intervals concern panel composition. Neither provides a threshold for audibility.

## Outcome on the reserved music

All eight endpoints and four control graphs completed 576 native long-form renders and 144 raw reconstructions on the matched MP3 subset. Including untreated copies on each applicable route gives 780 case/path score records. The short recheck completed 320 new native roles with 128 passing PCM correspondence checks. The comparison unit below is the recording. Each of the four contrasts uses the same twelve works. The table gives native paired fresh-minus-repeated differences as a percent of the observed repeated mean. Brackets are the paired delta interval divided by that same mean. Positive is higher error.

| Schedule / P74 seed | MR | HF SC | Within-band dynamics | HF PCM RMS |
| --- | ---: | ---: | ---: | ---: |
| 851 / 12 | +0.369 [+0.167, +0.572] | +0.311 [+0.190, +0.451] | -0.096 [-0.150, -0.047] | -0.220 [-0.345, -0.096] |
| 851 / 13 | +0.223 [+0.074, +0.383] | +0.137 [+0.024, +0.278] | -0.014 [-0.029, +0.0004] | -0.061 [-0.100, -0.024] |
| 852 / 12 | +0.671 [+0.291, +1.042] | +0.608 [+0.347, +0.910] | -0.287 [-0.434, -0.165] | -0.511 [-0.797, -0.226] |
| 852 / 13 | +0.446 [+0.109, +0.773] | +0.071 [-0.265, +0.336] | -0.157 [-0.238, -0.081] | -0.410 [-0.656, -0.170] |

The primary spectral improvement did not replicate. MR worsened on 8–11 recordings per contrast, with all four intervals above zero. Three HF SC intervals are above zero. Calibrated HF magnitude RMS error increases at every combination by 2.27e-5 to 8.04e-5 PCM RMS, with all four intervals above zero. Shape and envelope error means rise in all four. Coherent HF error decreases 0.046–0.469%; mid/side PCM error means also decrease. Within-band dynamics intervals favor fresh exposure in three comparisons. Native clean identity has mixed MR/HF SC and HF PCM changes. These metrics do not establish perceptual preference.

- **Frozen parents.** All four fresh endpoints worsen both native music MR (+0.409–0.982%) and HF SC (+0.490–0.824%) with all corresponding intervals above zero. The repeated controls have mixed MR directions relative to the parents and all four HF SC means rise. This is a continuation failure for the stated spectral objective.
- **Untreated and historical controls.** Against untreated compression the fresh endpoints improve MR 7.30–8.41%, HF SC 5.65–6.02%, shape 19.88–20.70% and envelope error 5.60–7.40%, with HF SC improving on all twelve recordings at each endpoint. HF PCM worsens 1.39–2.24%, with all four intervals above zero. Against historical legacy MR improves 2.12–3.29% and HF SC 3.08–3.47%. Against identity through DSP MR improves 5.99–7.11% and HF SC 5.03–5.41%. Much of the restoration capability was already present at the frozen starts.
- **Matched stages and codecs.** MP3 raw MR rises 0.116–0.731% at every origin, before fusion. Native MP3 MR also rises at every origin. HF SC on MP3 is heterogeneous; raw and native both favor fresh on schedule 852 seed 13 in mean only. On AAC and Vorbis all eight native MR/HF SC pairs of intervals are adverse. The amplitude problem is visible before DSP and on multiple codecs. Only the MP3 subset has raw traces.
- **Short development and speech.** On reused P84 music, all four native HF SC exposure intervals cross zero, while within-band dynamics and HF PCM intervals favor fresh throughout. Speech MR/HF SC means rise at all four origins, with two MR and one HF SC intervals above zero. This short recheck would have understated the long-form music regression.
- **Counterexample.** For schedule 852 seed 12, the largest recording-level HF SC increase is 0.664855 to 0.676430 on source `ad04de3615f1` (Deep Within The Shadows). Its calibrated reference HF RMS is 3.708e-4. Magnitude RMS error increases from 2.465e-4 to 2.508e-4 while HF PCM error falls from 4.073e-4 to 4.047e-4. The other combinations' largest adverse HF SC increments are 0.005813, 0.004967 and 0.004029. All cases and bootstrap deltas remain available.

### Post-hoc accounting of the PCM improvement

To distinguish closer magnitude from a smaller phase-interaction term, the frozen native outputs were rescored with the existing [P73](capacity-tradeoff-p73.md) whole-excerpt Parseval decomposition on all 36 paired cases. The new arm lowers >=8 kHz prediction power by 0.110–0.987% relative to repetition. Reference mean power is 0.0010804 in full-scale PCM squared, while even the repeated controls have means of 0.0006560–0.0006714. HF magnitude-error power increases at all four combinations (by 1.28e-6 to 5.98e-6), but HF total error power falls. The symmetric magnitude factor accounts for 96.3–97.3% of the decline in phase-interaction power. This is algebraic attribution. It describes how changing magnitude affects the measured waveform error in the presence of phase mismatch; it does not estimate a causal fraction or listener preference. The whole-excerpt diagnostic supplements the registered time-local spectral metrics.

### Decision

Keep the frozen parents as research comparisons. No P85 weight qualifies for a default change or a larger unchanged continuation. The next narrow question is which part of a canonical update pulls the predicted magnitude down when reference high-band power is already underestimated. Use the two P85 **training** schedules, frozen parents and copied optimizer states to compare the separate direct, raw and fused spectral contributions on paired versus identity material. Measure their actual finite effects on signed band-energy deficit and original-reference spectral shape at the direct and reconstructed stages. Keep matched untreated/parent controls and all adverse cases. P39 and P75 studied gradient conflict; P73 measured the opposite magnitude/phase tradeoff during a capacity change. The specific target here is explaining schedule-dependent HF attenuation before another loss or budget change. P85 music is now exposed and can only supply rechecks in future tuning.

### Listening and stored evidence

The separate local listening bundle contains twelve ten-second trials using the registered MP3 excerpts. Each schedule/origin combination receives three sources via seeded allocation independent of model scores. The six blinded conditions include fresh, repeated, parent, untreated, hidden reference and a low-pass anchor. Each trial uses a single common gain and preserves its original stereo sample rate. All 84 WAVs were checked, and hidden references equal the shown references byte for byte. No ratings were collected. The modest per-combination listener subset does not represent every codec.

## Reproducibility

- [Experiment runner](../../training/scripts/run_schedule_replication.py) prepares and reserves sources, registers the full schedules, trains from verified parents, and freezes the complete endpoint set.
- [Review runner](../../training/scripts/review_schedule_replication.py) scores long-form cases and the short development recheck, including same-source comparisons by codec and complete per-recording deltas.
- `data/runs/schedule-replication-p85-20261118/` holds registrations, training snapshots, publisher source and pair receipts, endpoint/graph hashes, the pre-scoring review source, original-reference outputs and assessments.
- `data/runs/schedule-replication-p85-report-20261118/` contains the 32,856-row comparison CSV, supplemental replay hashes, and per-case power components with their local analysis scripts.
- [Listening pack generator](../../training/scripts/prepare_schedule_listening.py) produces `data/runs/schedule-replication-p85-listening-20261118/listening/index.html`; the key is outside the listener directory. The objective report, ratings status and real-time qualification remain separate.
- Forty-four focused tests passed. The historical listening-pack test emitted SciPy/NumPy deprecation warnings. Frozen training and scoring code identify the actual execution; the repository training runner additionally skips verified completed endpoints on a resume.
