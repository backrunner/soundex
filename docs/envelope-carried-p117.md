# P117 carried GRU state versus a matched restart control

[P116](bounded-context-p116.md) found that envelope GRUs trained on
independent 256-frame segments drift when streamed, and that bounding the
state age at deployment removes the drift. P117 tests the training-side
alternative: train with the true stream state carried across consecutive
windows, so the model learns to run unbounded and can use more than 0.68 s of
history. No default, release or listening decision follows.

## Design (registered before data generation)

`training/scripts/run_envelope_carried_p117.py`, registration
`data/runs/envelope-carried-p117-20261129/registration.json`.

**Data.** P117 uses the P115 work pool, split and genre-tempered weights: 326
train and 16 validation works. Each train work contributes ten 30-s
contiguous crops from the publisher original:
- each crop has one codec (rotating over the nine non-held-out codecs), one
  channel view (recipe weights) and one sample rate (alternating 44.1/48 kHz);
- 3,260 sequences and 35.8M frames in total (P115: 33.9M), with no codec
  failures;
- validation uses 2 sequences per validation work (32 in total).

**Arms (truncated backpropagation through time).** Each update reads one
256-frame window per batch slot, advancing 224 frames along its sequence.
Both arms read identical windows, identity flags, gains and supervised frames
(the last 224 of each window), from an arm-independent random stream. They
differ only in each window's initial GRU state:
- **restart:** a zero state, so the first 32 frames are warmup (P113 practice);
- **carried:** the stream state saved after 224 frames of the previous window
  of the same sequence, detached. A sequence's first window starts from zero
  in both arms.

Tests check that carried windows reproduce one unbroken GRU run, that
schedules match, and that losses are identical while every slot is fresh. The
recipe is otherwise P113's: 219,297 parameters, 65,536 updates, batch 64,
seeds 1 and 2, final endpoints. Each run took 3.5 h on CPU.

**Rules.** Evaluation is shared with P115 on 64-s native excerpts of the
fresh P115 and P114 panels, pooled over all 40 works. Each arm is evaluated in
its matched deployment: carried streaming, restart bounded 256/32.
1. **Learning:** final validation below step 0.
2. **History use (primary):** in both seeds, carried streaming below restart
   bounded, with clean preserved LSD not an increase.
3. **Stream stability:** in both seeds, carried streaming's last 16-s part
   minus its first is not an increase.
4. **Candidate:** carried streaming below the native P74 parent on each panel,
   with clean LSD not an increase, in both seeds.

## Training-side validation (monitoring only)

Level error over 30-s validation streams, all bands above 4 kHz:

| Arm | Streaming s1 / s2 | Bounded s1 / s2 | Streaming by 5 s (s2) |
| --- | ---: | ---: | --- |
| Carried | 10.68 / 10.69 | 10.82 / 11.00 | 10.83 ... 10.64, flat |
| Restart | 10.62 / 10.85 | 10.65 / 10.73 | 10.57 rising to 11.08 |

On held-out works from the training distribution, the carried arm was stable
and slightly better streamed than bounded.

## Results

Recording means, 40 works pooled (ERB RMS / bias, dB):

| Path | All | P115 panel | P114 panel | Clean LSD |
| --- | --- | --- | --- | ---: |
| P74 parent | 13.75 / -9.74 | 14.69 | 12.33 | 0.35 |
| Restart bounded, s1 / s2 | 10.56 / 10.21 | 11.19 / 10.65 | 9.61 / 9.55 | 0.55 / 0.61 |
| Restart streaming, s1 / s2 | 11.81 / 14.25 | | | 0.41 / 0.36 |
| **Carried streaming**, s1 / s2 | **12.72 / 11.86** | 13.88 / 12.45 | 10.97 / 10.98 | 0.51 / 0.73 |
| Carried bounded, s1 / s2 | 11.15 / 10.79 | 11.72 / 11.01 | 10.29 / 10.46 | 1.10 / 0.97 |

Biases for the main paths: restart bounded -5.34 / -4.54 dB, carried
streaming -7.70 / -6.41 dB.

| Rule | Seed 1 | Seed 2 | Verdict |
| --- | --- | --- | --- |
| 1. Learning | 48.8 to 10.7 dB | 49.1 to 10.7 dB | met |
| 2. Carried streaming - restart bounded | +2.16 [+1.36, +2.97], 34/40 adverse | +1.65 [+0.98, +2.35], 34/40 adverse | **not met** (worse) |
| 3. Carried streaming, last - first part | +0.14 [-0.60, +0.88] | +0.20 [-0.58, +0.98] | met |
| 4. Carried streaming - P74, P115 / P114 | -0.81 [-2.69, +0.92] / -1.36 [-2.42, -0.20] | -2.24 [-3.80, -0.79] / -1.35 [-2.52, -0.05] | **not met** (seed 1, P115 panel) |

Clean preserved LSD versus restart bounded is -0.04 [-0.20, +0.08] and
+0.12 [-0.20, +0.51]. The primary deficit holds on both panels and without
the four accepted-author works: +2.31 [+1.44, +3.28] (seed 1) and +1.76
[+1.01, +2.56] (seed 2).

**The deficit is a stationary under-prediction, not drift.** Per 16-s part,
carried streaming is 12.48, 12.50, 13.09 and 12.62 dB (seed 1), against
11.32, 11.13, 11.42 and 10.93 for the same weights bounded. The offset is
present from the first part, and its bias is about 1.5 dB lower throughout.

**History hurts this model on new works.** Carried streaming minus carried
bounded is +1.57 [+0.78, +2.38] and +1.07 [+0.45, +1.71] dB, with bias
-1.82 and -1.70 dB. Training-side validation did not show this (by 0.1-0.3
dB, carried streaming was the better of the two). Two causes cannot be
separated here:
- long-context level estimates fitted to training works failing to transfer
  to source-disjoint works;
- the validation ruler (all bands, level L1) differing from the panel ruler
  (missing region, ERB RMS).

**Drift control.** Restart streaming drifts as P116 predicted: last minus
first is +0.49 [-0.25, +1.24] (seed 1) and +2.92 [+1.99, +3.86] (seed 2).
P113 streaming drifts +0.32 / +2.10. Carried training removes the drift.

**Other reported results.**
- Restart bounded minus P115 A bounded: +0.21 [-0.02, +0.46] and -0.12
  [-0.28, +0.03]. Contiguous long-crop sampling neither helps nor hurts.
- Carried *bounded* adds more high band to clean input: clean LSD 1.10 /
  0.97, clean HF error -93 / -94 dBFS (restart bounded: -102.1 / -102.5). Its
  fresh short states are rarer in training.
- Runtime: carried streaming costs the same as P113 (max 0.49 ms per hop
  stereo, availability met in all four bench cases).

## Interpretation

Training with carried state does what it was designed to do mechanically: a
stable stream with no drift over 64 s. But on source-disjoint works it
settles about 1.5-2 dB below the level that the same recipe reaches with
bounded context. The matched restart control, deployed bounded, is better in
both seeds on both panels.

For this envelope model and data size, history beyond about 0.7 s did not
improve missing-band estimates on new works, and the long-context state
transferred worse. Bounded context (P116) remains the deployment of choice.
P117 does not establish that history can never help:
- it tests one architecture, one sequence length (30 s), two seeds and no
  listening;
- the validation ruler did not anticipate the panel result.

## Next steps

- **Diagnose before revisiting.** Score the carried arm's missing-region ERB
  on training-side validation and on training works. That separates
  overfitting of long-context level estimation from a validation-ruler
  blind spot.
- **Validation ruler.** Future envelope studies should monitor missing-region
  ERB RMS on degraded low-bitrate validation streams, not only all-band level
  L1.
- **Revisit** history use only with a registered change that limits
  work-specific context fitting, for example far more distinct works per
  update or state regularization. Use a matched restart control and newly
  reserved long excerpts. P114 and P115 are now exposed.

## Evidence

- `data/runs/envelope-carried-p117-20261129/`: registration, cache index and
  provenance, training logs and histories, endpoints and artifacts.
- `data/runs/long-evaluation-p117-20261129/`: joint registration, cases,
  renders, records, summary, contrasts, runtime.
