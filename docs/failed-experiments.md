# Failed and unqualified experiments

This is the mandatory lookup before a new experiment. It records rejected routes,
unqualified candidates and inconclusive diagnostics, not a claim that every related
architecture is intrinsically ineffective. The linked reports retain exact budgets,
seeds, metrics, counterexamples and local evidence paths. Raw local reports and
frozen checkpoints remain available; they are not public training-data artifacts.

The current default weights are unchanged. P38 completed the detector-conditioned
backbone comparison; both output paths failed their registered screen. P39–P43 are gradient, update-transfer and timing diagnostics. Later entries
distinguish adapter training, analytic interventions and calibration explicitly;
see the latest status in the table and [research index](research.md).

## How to use this record

[P117 carried state](envelope-carried-p117.md) failed its primary
history-use rule and its candidate rule. Carried streaming minus restart
bounded ERB RMS was +2.16 [+1.36, +2.97] and +1.65 [+0.98, +2.35] dB (34/40
adverse in each seed), on 64-s native excerpts of the P115 and P114 panels.
Seed 1 versus P74 on the P115 panel was -0.81 [-2.69, +0.92]. Stream
stability was met. The deficit is a stationary under-prediction present from
the first 16 s, and history worsened the same weights by +1.57/+1.07 dB
against bounded. Training-side validation (all-band level L1) did not
anticipate this. Evidence is in `data/runs/envelope-carried-p117-20261129/`
and `data/runs/long-evaluation-p117-20261129/`. Revisit only after
separating overfitting from the validation ruler, and with a registered
change that limits work-specific context fitting, on newly reserved long
excerpts.

[P115 work diversity](envelope-diverse-p115.md) failed its work-diversity
rule and its capacity rule. Arm A minus bounded P113 was -0.36 [-0.66, -0.09]
and -0.10 [-0.38, +0.17] dB (screen-passing works). B minus A was -0.04
[-0.17, +0.09] and +0.14 [-0.09, +0.44]. Both arms met the candidate rule
against P74 (-2.9 to -3.9 dB) and the B runtime rule (1.80 ms per hop at 48
kHz stereo). The additions were 103 electronic works from four authors, all
four of whom also appear on the P114 panel; excluding those works does not
change the result. Evidence is in `data/runs/envelope-diverse-p115-20261129/` and
`data/runs/long-evaluation-p117-20261129/`. Revisit diversity with genre
breadth beyond electronic. Do not add capacity to this recipe without a new
bottleneck hypothesis.

[P116 bounded context](bounded-context-p116.md) failed its registered
state-policy rule on the reserved 24-work P116 panel (64-s native excerpts).
Bounded minus streaming ERB RMS was -0.46 [-0.98, +0.02] dB for seed 1 (10/24
adverse, including four of six ambient works) and -2.60 [-3.39, -1.74] for
seed 2. Its candidate rule was met: -3.67/-3.92 dB against the native P74
parent in both seeds. Other costs and failures:
- paired preserved LSD rose by +0.38 [+0.01, +0.95] dB for seed 2;
- bench availability failed for bounded 44.1 kHz stereo (0.145% worker misses
  alongside late producer hops; processing max 0.55 ms).

Streaming P113 seed 2 did not resolve against P74 on these excerpts (-1.32
[-3.34, +0.52] dB), a scope limit on P113's 10-s result. Evidence is in
`data/runs/bounded-context-p116-20261129/`. Revisit the state policy with
training-side carried state against a matched restart control on newly
reserved long excerpts. Do not retune the period, warmup or crossfade on this
panel.

[P113 envelope scale](envelope-scale-p113.md) met its primary rule but
failed its incremental rule. ERB RMS versus the gated P111 candidate of the same
seed was -0.53 [-1.47, +0.59] and -0.68 [-1.49, +0.23] dB: broader exposure and a
4x budget gave no resolved gain over the 16,384-update recipe on the new panel.
The exposed P112 electronic recheck stayed unresolved (-0.54/+0.07 dB). Evidence
is in `data/runs/envelope-scale-p113-20261124/`. Revisit with more distinct works
rather than more crops of the same 235. Register genre-targeted coverage and
evaluate on a newly reserved panel.

[P112 fresh sources](envelope-fresh-sources-p112.md) failed its restoration
rule in both seeds. ERB RMS versus the native P74 parent was +0.65 [-0.68, +2.31]
and +0.15 [-0.86, +1.20] dB, 7/15 recordings adverse each. Its clean rule failed
for seed 1 (+1.27 [+0.18, +2.61] dB). This was the first source-disjoint test
after five design rounds on the exposed P88 panel. The panel covers only
electronic works, and development selection and genre shift are confounded.
Evidence is in `data/runs/envelope-fresh-p112-20261124/`; its catalog now
reserves the 16 works. Revisit only with new design changes registered before
scoring on new reserved works from other genres. Do not rerun P111 settings on
this panel or tune to it.

[P111 fill gate](envelope-fill-gate-p111.md) failed its registered
two-seed clean-preservation rule. Seed 1's clean preserved LSD versus the native
P74 parent was +0.68 [+0.12, +1.34] dB, 6/16 works adverse. Its absolute clean
high-band error (-92 dBFS) was no higher than P74's (-88 dBFS). Seed 2 passed
both parts, and native output matched the gated proxy exactly. Evidence is in
`data/runs/envelope-gate-p111-20261124/`. Revisit with listener ratings from
`data/runs/envelope-listening-p111-20261124-v2/`, or with a registered bypass
study. Do not retune the gate bounds on these works.

[P110 native envelope](envelope-native-p110.md) failed two registered
criteria. v1 is an invalid measurement: the stream-eval legacy limiter differed
from the SmoothKnee limiter of every comparator render. In v2, clean-input
preservation failed against the native P74 parent: +0.90 [+0.34, +1.57] and
+0.38 [+0.15, +0.68] dB preserved LSD, 15/16 works adverse, with part of the cost
from limiting the added high band. Realtime availability failed in 3/4 cases
(worker misses up to 9.0%, callback stalls up to 33 ms, late producer hops), while
per-hop compute stayed at or below 0.53 ms with zero processing overruns. Evidence
is in `data/runs/envelope-native-p110-20261124{,-v2}/`. Revisit clean preservation
with a registered bypass/gating study using prospective thresholds, and
availability with a vectorized GRU and a separately registered realtime-producer
configuration.

[P108 learned envelope](learned-envelope-p108.md) met its learning and
transfer rules but failed its parameterization rule. Band and per-bin outputs had
equal missing-band envelope error (+0.05 [-0.33, +0.44] and
+0.08 [-0.30, +0.45] dB). Both arms failed clean-input preservation: preserved
LSD was 5.7-6.0 dB (band) and 7.8 dB (bin), against 0.70 dB for the P74 parent,
on all 16 clean works. The ported Rust detector stays active on ~99.9% of clean
frames. Endpoints and per-case records are in
`data/runs/envelope-predictor-p108-20261122/`. [P109](envelope-clean-preservation-p109.md)
answers the clean failure. Revisit band versus bin only with a native renderer
and a different question than envelope error.

[P107 missing-band baseline](missing-band-baseline-p107.md) is a measurement
with no candidate or acceptance rule. Its first two scoring runs are invalid
measurements, retained with `superseded.json` under
`data/runs/missing-band-baseline-p107-20261122{,-v2}/`. The first needed 90% of
bins up to Nyquist to be missing; noise-floor references left every oracle path
untreated. The second used sqrt-Hann oracle analysis, which leaked low-band
power over the high band, and a long-term-mean mask dominated by the few frames
in which codecs retain high bands. Both were detected by oracle sanity checks
before interpretation. The v3 run uses Rust-matching Hann WOLA and a per-bin
median-ratio mask. Revisit the mask only with a prospectively stated reason
independent of model rankings; the mean-rule and -6/-20 dB fields stay reported.

[P83](realized-relation-updates-p83.md) is a completed, unqualified finite-update
diagnostic: all four P74 origins, old/direct/raw/fused circular arms, 16 updates
each (256 total), 800 fresh native roles and 320 passing correspondence checks.
Four old step-2 model/Adam controls are exact; 58 focused tests pass. Auxiliaries
learn paired-fit risk and all 192 relevant actual steps descend their auxiliary
direction, but all 12 native incremental MR/HF-SC intervals cross zero under both
registered bootstrap seeds. Raw HF-SC means rise at all origins despite small
coherent gains. Case `10/1`, source
`51019ced2a92e4b7096c9eeb257296c3b6d772b3836a7d48abd2fd533ff298fe`, has adverse raw
HF-SC increments `9.440272e-6` to `2.084634e-5`; absolute PCM errors and every
counterexample remain in the report/assessment. Raw clean-fit relation risk also
rises at every origin; small absolute dimensionless increments accompany relative
increases up to 3.636122%. Old continuation versus frozen parent improves paired
fit risk but raises native spectral means and coherent intervals. This does not
establish overfitting or an architecture ceiling, and legacy is not rescored.
The initial bootstrap seed 83 differs from protocol seed 71; a full seed-71
supplement was registered before endpoint freeze/scoring, preserving all original
outputs. Main evidence is `data/runs/realized-relation-updates-p83-20261117/`, with
controls under `data/runs/realized-relation-updates-p83-controls-20261117/` and
review under `data/runs/realized-relation-updates-p83-summary-20261117/`.
Revisit by isolating canonical versus gain-64 continuation and repeated versus
fresh training-only crop exposure with matched moments/budgets and fixed original
references. Do not repeat unchanged phase scaling, discard clean examples, promote
a tiny coherent mean, or call 18.724499 seconds of unique fit support full-library
training. No new timing, independent-test or listening qualification is present.

[P82](realized-phase-relations-p82.md) is a completed but unqualified mechanism
diagnostic: 32 frozen P74 probes, 40 saved P80 native traces and 32 exact gradient
replays, with zero optimizer updates. Direct versus reconstructed phase relations
have different gradients, but full routed MR conflict counts remain those of the
old objective. Raw circular adds three clean-music head conflicts while resolving
one; seed-20261013 phase draw 5 changes mixed-head/clean-music MR cosine from
`+0.317843` to `-0.481168`. The four source hashes and every adverse/resolved stratum
are in the detailed report and `data/runs/realized-relations-p82-balance-20261116/`.
These are derivative counterexamples, not measured audio regressions or an
architecture rejection. The initial wrapped-direct finite-difference fixture
crossed a zero cusp: 59 tests passed and one failed before any real-data probe.
Its source, failed assertion and values remain under
`data/runs/realized-relations-p82-controls-20261116/`; a frequency-varying smooth
fixture passes unchanged tolerances, and final controls total 61 passing tests.
All native old scores reproduce; phase-risk correspondence passes analytic bounds
without proving derivative parity or audible benefit. Main/summary evidence is
`data/runs/realized-relations-p82-20261116/` and
`data/runs/realized-relations-p82-summary-20261116/`. Revisit through matched finite
persistent-Adam and native spectral/preservation measurements under protocol v2,
with old/direct/raw/fused controls and all origins. Do not turn isolated-stratum
or head-only cosine improvements into full-model quality, drop clean examples,
tune a phase threshold, or infer a capacity ceiling from this frozen audit.

[P81](evaluation-audit-p81.md) records measurement/interpretation limitations, not
a new trained candidate. Analytic controls expose zero envelope dynamics for
constant-energy frequency motion, a Hann endpoint blind spot, silently intersected
metric schemas, and a real `-5.960464477539063e-8` SC change below the historical
`4.76837158203125e-7` FP32 ruler. The new strict/additive evaluator addresses these
issues while retaining every old score and gate. All 144 native-versus-old
reaggregations are exact; all eight P80 relation endpoints still have primary
MR/HF SC intervals crossing zero. Circular complex intervals increase at all
four origins; no restored-audio quality gain is established. Original P80 source
counterexamples and historical decisions remain valid records, not architecture
rejections. Evidence: `data/runs/evaluation-protocol-p81-20261116/`, with separate
control/validation snapshots linked in the report. A one-frame shape fixture's
unused temporal return emitted warnings in the first passing test run; that
source/log is retained and the fixture now uses three identical frames.
Revisit with distinct direct-versus-realized phase-relation mechanism checks and
a prospectively registered matched budget, not retrospective threshold fitting,
unchanged two-step retries or automatic full training/default promotion.

[P80](phase-relations-p80.md) records an initial numerical fixture failure before
any optimizer update: two assertions incorrectly expected nonzero phase gradients
for `1e-8` PCM below the existing reference phase floor; 21 other checks passed.
Exact source/failure evidence remains under
`data/runs/phase-relations-p80-controls-20261116/`. Corrected controls explicitly
distinguish supported/unsupported weak signals and retain magnitude supervision.
No floor or acceptance gate changes. The completed diagnostic has 32 gradient
probes, 16 two-update endpoints (16 new relation and 16 control-replay updates),
400 new native roles and 40 passing parity checks. All eight joint-transfer gates
fail versus matched old: MR/HF SC changes remain below the numerical ruler and
realized-complex means rise. Circular and wrapped losses do decrease on the fixed
fit bank, so this is not a disconnected loss or failed training execution.
Counterexamples include `83d9806a...` (seed-12 magnitude circular complex
`+7.247869e-7`) and `88ea9784...` (seed-13 magnitude circular complex `+7.564885e-7`);
full hashes, absolute errors and all strata remain in the linked report.
Evidence: `data/runs/phase-relations-p80-20261116/` and
`data/runs/phase-relations-p80-fit-review-20261116/`. The two-step result is
inconclusive about audible quality, convergence, overfitting or a family ceiling.
Revisit with fixed-kernel direct versus reconstructed phase-relation derivative
and native controls; do not repeat unchanged scaling, select origins, promote
weights, or infer a universal DSP obstruction from the mixed raw/fused behavior.

[P79](parameter-outputs-p79.md) completes all 32 frozen P77 parameter combinations,
5,860 records and 57 new native correspondence checks; zero optimizer updates.
The readout explains 98.67–101.48% of the tiny paired native complex decrement,
while HF SC/shape remain mixed and MR changes stay below the registered numerical
ruler. This is inconclusive about quality, not an architecture failure. Native
shape counterexamples include `beb6132a...` (+3.663991e-6, seed-12 phase) and
`2b09292c...` (+2.034809e-6, seed-13 magnitude); full hashes and all absolute errors
remain in the detailed report and `data/runs/parameter-outputs-p79-20261116/`.
Do not select a hybrid, reset all moments, repeat unchanged scaling or erase P77.
Revisit with independently specified phase-relation derivative/output controls,
auditing the existing legacy helper against the active objective first.

Eight once-only P79 late-producer cases pass fixed-timeline fault recovery and
protected dry alignment (zero observed error), but retain 85 presentation misses;
all eight fail unchanged normal availability screens on deliberately faulted input.
Compute peaks at 1.662792 ms with no hop overruns. Case 02 also misses callback 558
outside the injected bursts: only 0.112334 ms of actual window is available for
0.895208 ms processing. Every case warms history for 240 hops (startup 80 + two 80).
These functional successes do not establish audible transition quality or device
continuity. Evidence: `data/runs/late-producer-p79-20261116/`, including case 02's
unforced counterexample. Revisit in an actual host/device with real presentation
timing and physical stereo music; retain fixed buffering, resets and all failures.

[P78](adam-worker-attribution-p78.md) completes exact replay of all sixteen P77
model/Adam endpoints and first-update attribution. No new quality candidate is
trained: the inherited readout moment supports the auxiliary at all four origins,
and second-moment interaction does not swallow the added step. Hidden-layer
directions are mixed; do not reset the full optimizer or repeat unchanged scaling.
Evidence: `data/runs/adam-contributions-p78-20261116/`. Revisit with identified
finite output contributions from the base/hidden/readout changes, keeping original
targets and frozen matched endpoints; local directions are not native audio gains.

The sixteen once-only P78 event cases all reconcile final counters. Case 07
(seed 20261013 phase, 44.1 kHz synthetic stereo, QoS) fails the existing miss ratio:
callback 134 follows late callback 133 too quickly, leaving only 0.009666 ms for
input 133, which is superseded; callback 135 then rejects the gap-invalid result.
History warmup rises to 160 hops. Case 12 (seed 20261013 magnitude, 48 kHz mono mid
music, QoS) retains an allowed isolated miss: processing is 2.459625 ms but the
actual presentation window is 1.892333 ms. All outputs remain finite and complete.
This instrumented, narrower host simulation cannot erase P77 or qualify a device.
Evidence: `data/runs/context-events-p78-20261116/`. Revisit with explicit actual-host
timing/late-producer controls or real integration; preserve the fixed timeline,
gap reset and causal warmup, and never hide compressed windows by slowing replay.

[P77](phase-step-p77.md) completes sixteen two-update proposals, eight equivalent
duplicates and 400 additional native roles. Every forward/model/Adam equivalence
control and native correspondence passes, but all four joint-transfer gates fail.
Gain64 realized-phase versus gain64 old reduces realized complex only
0.00000594–0.00001964%, while MR and independent HF SC increase by similarly tiny
amounts. Old-only gain64 lowers MR slightly but raises realized complex: a larger
physical step alone does not resolve the tradeoff. This is an unqualified
conditioning diagnostic, not convergence, audible quality or a capacity ceiling.
All endpoints, recording counterexamples and receipts remain under
`data/runs/phase-step-p77-20261116/`. Revisit only with an identified change in fit
objective/update contribution and newly frozen matched controls; do not tune
multipliers to these transfer recordings or extend this unchanged recipe.
The separate actual-worker grid executes all 48 cases once, with six failures
(03,21,31,43,46,47),14 presentation misses and one processing-period overrun.
Observed maximum compute is 2.967958 ms; four cases restart dry history warmup.
The final harness drain check falsely expects 1,100 worker inputs after one queue
rejection; 1,097 processed plus two discarded account for 1,099 enqueued inputs.
The original failure stays retained, and its availability still fails. Read-only
review binds every case; source fixes accounting and captures metrics after join
without a timing retry. Frozen maxima may race the final worker metric store.
Evidence remains under `data/runs/context-worker-p77-20261116/`; short host replay
is not a physical-device, final-call timing or listening qualification. Revisit
runtime only with changed event attribution/integration and a new fixed protocol.
Preserve all P76 failures and historical timing evidence.

[P76](phase-routing-p76.md) completes twelve two-update proposals across all four
P74 starts with copied Adam, old/direct-complex controls and 850 native roles.
All four registered joint-transfer gates fail; MR changes versus matched old are
only -1.528e-9 to +2.376e-9 and incremental native PCM RMS peaks at 2.655e-8.
This is an unqualified finite-transfer diagnostic, not evidence of audible harm,
a phase-family ceiling or sufficient reason to extend training unchanged.
All 17 native correspondence checks and exact old-control model/Adam checks pass.
Initial preparation fails before any updates because
the first8 fit draws cover all3 inherited speech work groups, leaving no fully
source/work-disjoint transfer draw. Failure/source evidence remains in
`data/runs/phase-routing-p76-20261115/`; V2 reserves the lexicographically last
speech group before fit selection, without relaxing isolation or dropping speech.
The completed V2 evidence is under `data/runs/phase-routing-p76-20261115-v2/`.
Its first read-only displacement helper fails on absent optional DSP trace fields;
the corrected review binds that failure and reads actual native conditions, with
no rerender or optimizer step. All exact endpoints, counterexamples and receipts
remain in the linked report. Revisit only after a physically observable update
conditioning hypothesis with forward/Adam-equivalent controls; no multiplier
tuning to these transfer cases, changed acceptance thresholds, timing retry,
default promotion or runtime-contract change.

[P75](realized-supervision-p75.md) is a completed frozen diagnostic, not training
or a quality failure. All four P74 16,384-update endpoints remain unchanged;
32 endpoint/draw probes use the first eight TRAIN draws and zero optimizer steps.
The initial FP32 attempt retains 19 completed probes and its decomposition failure
at seed 20261013 magnitude / draw 3 (one entry differs by 9.173527e-7). A separately
registered FP64 audit passes the unchanged tolerances, maximum 5.552e-15.
All original failures/source and corrected receipts remain under
`data/runs/realized-supervision-audit-p75-20261113{,-fp64}/`.
The simple missing-synthesis-supervision hypothesis is unsupported: direct versus
realized complex whole-model gradient cosine has median 0.990040, positive 32/32.
Magnitude MR versus realized complex conflicts in 19/32. A fixed 0.1 full-model
auxiliary leaves nine old/complex conflicts; HF-magnitude adverse directions
increase from three to four (new counterexample: seed 13 magnitude / draw 3).
These are local derivative observations, not finite Adam, audible effects or
architecture ceilings. No thresholds/coefficients were tuned, no timing retry or
default promotion. Revisit with phase-head auxiliary routing while the backbone
retains its old joint objective, and require native/finite-step transfer on fixed
TRAIN controls. Keep direct-complex reweighting distinct from a loss-location
claim, and reject coherent gains obtained only by reducing recovered high bands.

[P74](phase-temporal-p74.md) implements small phase observations before the joint
band TCN, with a same-parameter magnitude-only control (216,802 parameters each).
This changes observation location rather than repeating P69's final phase head
or P72's wider magnitude backbone. All four 16,384-update endpoints and fixed
reviews complete with valid hashes/finite model and Adam states; no execution
failure. The registered two-seed native MR/HF SC criterion fails: MR -0.040630% /
+0.165277%, HF SC +0.005631% / +0.034812% against matched magnitude controls.
MR has 6/20 and 10/20 adverse source means; HF SC has 7/20 and 11/20. The other
native music panel is also mixed (-0.148400% / +0.206354%); native speech MR
worsens in both seeds. Legacy-relative spectral progress remains distinct
(MR -3.241320% / -3.448509%). TRAIN interventions show learned phase-history use
on every probe; this is not an unused-branch result or architecture ceiling.
All 52,000 trained compute hops fit 5 ms and their hop periods (maximum
2.449333 ms), but seed 12 phase has two late completions (2.263961 / 0.242502 ms)
and seed 13 magnitude has two (0.009536 / 0.554589 ms). No timing retry or
default promotion. All counterexamples, exact endpoint hashes, original timing
traces and audit bindings remain in the linked report and
`data/runs/phase-temporal-training-p74-20261110/completion-review-20261112/`.
Revisit only after a changed realized-spectrum supervision/representation
mechanism passes gradient/native checks, with separate fixed controls; inspect
worker wake/headroom separately. Do not repeat unchanged scaling or training,
select a favorable seed/codec, or generalize this failure to every phase model.
Listening, independent tests, convergence and real-device evidence remain open.

[P73](capacity-tradeoff-p73.md) completes a frozen P72 attribution: 2,080 exact
PCM decompositions and 640 matched-capacity factors, all 160 cases retained.
Native HF magnitude-error power decreases, but phase-interaction power increases;
94.45% / 93.60% of that increase is the symmetric magnitude factor, not a causal
phase-only percentage. Raw outputs already have the tradeoff. Most MR benefit is
above 12 kHz; existing MR dynamics worsens despite the independent panel's gain.
The other development panel retains 11/25 and 8/25 adverse recording means,
including raw regressions and seed-dependent native transfer. The one paced
failure is reproduced from saved traces: previous hop on time, delayed start,
next hop recovers. This direct replay is not the production worker or a device.
No new training, timing retry, runtime fix or promotion. All inputs/identities
verify; no registered execution failure. Revisit with phase observations inside
the small temporal representation and separately controlled realized-spectrum
supervision, after TRAIN gradient/native tests; do not repeat a wider magnitude
backbone or unchanged phase-only run. Detailed counters and evidence are in the
report; do not reduce enhancement or tune known-case thresholds to obtain a pass.

[P72](band-capacity-training-p72.md) completes all four 16,384-update trajectories,
480 native development roles, 160 long-form cases and 2,080 panel records. All
endpoint/optimizer/receipt checks pass; no registered execution failure. Double
versus small long-form native MR improves 0.919099% / 0.690461% and HF SC improves
0.789985% / 0.362459%, but shape is mixed, HF PCM worsens 0.980238% / 0.662302%,
and identity/cross-panel exceptions remain. The other native music panel has
MR +0.002340% / -0.290006%; do not select only the favorable panel. All 52,000 compute
hops stay below 5 ms with no service overrun, but seed 13 double has one paced
completion late by 0.217405 ms (wake 2.185114 ms, compute 0.698375 ms). This fails
continuous-deadline qualification; no timing retry or default promotion.
`completion-review-20261107/` preserves integrity, matched populations, every
counterexample and the exact late-hop trace alongside the original reports.
Revisit with a frozen-endpoint-supported phase/shape or source-transfer mechanism
and a separately measured wake/worker change; do not scale or extend unchanged
training. Convergence, listening and independent-test/device evidence remain open.

[P71](evaluation-capacity-p71.md) completes 280 fixed-path evaluation calibrations
and a 26,000-hop small/double feasibility screen. Spectrum-only blind spots remain:
energy-matched phase scrambling improves shape on 17/20 cases while complex
distance worsens on all twenty. All exceptions are retained, no new perceptual
score or retroactive P69 acceptance. Fresh 204,418/408,023-parameter fixtures pass
native parity, <5 ms compute and hop/paced deadlines (max 0.558/2.243 ms); this is
not trained quality or device qualification. P72's completed results above
supersede its launch status and include a trained paced failure. Its initial
missing-cutoff test-fixture failures are retained; no quality gate changed.
Do not equate a passing untrained screen with trained/release qualification.

[P70](baseline-metric-audit-p70.md) is a completed diagnostic, not new training.
All 160 native scores reproduce exactly and independent HF convergence retains
P69's legacy-relative gain and matched-control failure. The premise that all new
models lose to legacy is unsupported. Pure log distance improves on 18/20
energy-matched scrambled-HF controls while HF PCM worsens on all twenty; composite
MR and independent SC also retain two and one exceptions respectively. All
counterexamples remain in `data/runs/baseline-metric-audit-p70-20261104/metrics/`.
Thirty-two frozen endpoint probes show weak added-feature use, no output
saturation and remaining reference-informed magnitude/phase headroom. They are
TRAIN-fit/proxy diagnostics, not native intervention quality or achievable
ceilings. No runtime failure or new timing result; defaults unchanged. Revisit
the failed feature route only with a concrete representation/optimization change
and matched joint-decoder controls, not a longer unchanged phase-only run or a
metric selected to obtain a win. Perceptual and independent-test evidence remain
missing; full scope, exact endpoints and preserved records are in the report.

[P69](cross-phase-training-p69.md) completes four matched 16,384-update endpoints,
640 native roles and the P55 160-case recheck. Adjacent input fails its registered
two-seed matched-control criterion: native music MR is 0.003600% / 0.000632% worse
on the reserved review, and 0.004151% / 0.000784% worse on the exposed long-form
panel (19/20 and 16/20 adverse source means). Both arms slightly improve over zero
parents while retaining HF PCM/dynamics/source tradeoffs. All hashes, finite
endpoints and frozen backbones verify; no execution failure. The 52,000-hop trained
compute grid passes locally (max 1.419083 ms, no service overrun or paced lateness).
Retain all per-source records and prior runtime failures. Revisit only with a
changed, frozen-endpoint-supported feature-use/output mechanism; do not repeat
this recipe longer, promote it or infer a phase-model ceiling.

[P68](phase-gradients-p68.md) is a completed diagnostic and untrained feasibility
screen. All 64 frozen gradient probes and sixteen native parity replays pass;
native support improves objective agreement but paired/identity conflicts remain.
New cross-frequency phase observations and an equal-width control have no quality
score yet. All 52,000 measured hops stay below 5 ms (max 1.464625 ms), without
service overruns or paced lateness in this grid; prior timing failures remain.
The first causality test incorrectly demanded bitwise float32 equality despite
the same `1.192e-7` discrepancy in its frozen parent. Existing chunk tolerance plus
exact future/channel derivative checks resolves the measurement error. An initial
package-root launch failure produced no experiment. Both are retained in the
report. Next require matched fixed-budget training and final native spectral,
identity and continuity evidence; no default promotion or saturation-based retune.

[P67](fused-phase-p67.md) completes all eight 512-update calibrations and 240 native
roles. Native support improves mean spectral error in both seeds, but combined-arm
native MR gains are only 0.002671% / 0.001439%, with 5/8 and 2/8 adverse recordings
and slight HF PCM/dynamics regressions. Common controls reproduce P65 exactly.
No promotion or convergence claim. The original zero-update alias failure and
all endpoint counterexamples remain recorded; corrected execution completes.

[P66](phase-transport-p66.md) is a completed diagnostic, not improved weights.
Its 100 stage traces locate most P65 correction power in input-retained bins;
the new optional output-support constraint passes 2,270,400 native bin checks and
40 bit-identical final-output counterfactuals. Zero updates, no timing claim.
Above-16 kHz corrections largely survive fusion and still need better prediction;
identity DSP retains a separate limiting/reference conflict. The initial two-ULP
Parseval fixture failure is documented without changing audio gates. Further
training needs a verified fusion-aware objective and matched registered controls,
not an unchanged larger P65 budget.

[P65](band-phase-p65.md) completed both 512-update phase calibrations. Learning
and small history dependence are measurable, but native music MR slightly rises
in both origins; raw gains do not survive the matched native subset. The 52,000-hop
cost grid stays below 5 ms but retains one 3.026458 ms service call above its hop
period. No promotion. The missing-policy import failure and unused inherited-build
hash failure remain documented; completion-only recovery used unchanged frozen
runtime/data and reran neither training nor quality renders.

[P64](band-attribution-p64.md) completes codec decomposition, 2,720 PCM-path
identities and 640 magnitude/angular-factor comparisons using frozen P63 outputs.
MP3 gains carry most HF PCM cost; native interaction growth is mainly a magnitude
factor under imperfect phase, not large new angular changes alone. AAC has a
different tradeoff. Existing band late hops are 43, with 37 having short stage
service; no timing was rerun. No candidate is promoted. Root-path and numerical
reduction failures remain preserved, with unchanged audio acceptance criteria.

[P63](band-training-p63.md) completed six 16,384-update trajectories and the
recovered 160-case / 20-source P55 recheck. Native MR improves against both fresh
controls in both seeds (2.86% / 2.84% versus matched global), satisfying the
criterion for further study, but HF PCM/dynamics, source and AAC counterexamples
remain. The original 78,000-hop cost grid fails real-time criteria (paced band
maximum 12.734208 ms, 26 / 17 late completions). The StorageFull failure is retained;
verified storage-only continuation completed without retraining or rerunning
benchmarks. No independent test, listener/device qualification or default-weight
promotion is claimed. See the report and assessment artifact for all exceptions.

[P62](band-tcn-p62.md) implements the band TCN and passes numerical/native
parity plus the compute screen (maximum 1.218834 ms). Its paced case still fails
continuity: 2/1,000 completions late, maximum 3.622951 ms. Retain the state-size
preflight rejection and all measured failures. Zero training updates: this is
feasibility evidence, not improved audio or a qualified deployment model.

Completed bounded diagnostic: [P61](critic-objectives-p61.md) retains 768 gradient
records and 1,280 PCM probes. Structured-negative critics have prediction-uphill
saved-Adam directions on 15/16 fit batches in both origins. Every learned arm
loses to random features in source-equal mean MR probe benefit, with seven music
MR counterexamples and five feature-step regressions retained. Retire this
classifier recipe as the next auxiliary; no claim against all GAN/feature methods.
The [architecture review](architecture-evaluation-p61.md) proposes the matched
band-token causal comparison now prototyped in P62. No threshold change or promotion.

Completed follow-up: [P60](texture-context-p60.md) separates observed-band
summaries and structured negatives. All eight 1,024-update endpoints finish;
all four arms fail the prerequisite. Structured negatives fix phase/time-control
ranking but reverse actual prediction ranking to 3-4/45 music and 0/16 speech
sources preferring the reference. Context alone does not fix phase recognition.
Diagnose component gradients before considering separate task outputs; do not
retune mixture weights on exposed calibration or repeat unchanged training.
No restoration generator or deployment weight changes.

1. Find the closest previous route and read its report before changing training.
2. Name the unresolved hypothesis and the changed control, representation, data
   exposure or deployment mechanism. Do not repeat an unchanged rejected setup.
3. Freeze endpoints, budget and assessment rules before scoring. Preserve every
   seed and every measured run, including failures and invalid preflights.
4. Add the outcome here and in a detailed report: endpoint hashes/evidence paths,
   comparator, failed criterion, counterexamples, absolute and relative errors,
   runtime failures, limitations and the condition that would justify revisiting.
5. A corrected measurement may supersede an invalid measurement, but must not erase
   it. A diagnosis is not a quality-qualified model. Reused development recordings
   remain rechecks; fitted crops cannot establish cross-recording generalization.

Status meanings: **not qualified** means an overall restoration/runtime screen was
not met; **diagnostic** means the experiment cannot establish deployable quality;
**invalid measurement** means the measurement needs correction before interpretation.
A positive submetric is retained even when the candidate is not qualified.

## Registered P-series

| ID and evidence | Outcome / unsuccessful validation | What permits a new experiment |
| --- | --- | --- |
| [P67: fused spectral phase calibration](fused-phase-p67.md) | Completed early calibration, unqualified. Eight x 512 updates and 240 native roles verified; P65 common controls reproduce exactly. Combined native-support/fused MR improves mean music MR 0.002671% / 0.001439%, but 5/8 and 2/8 sources regress; HF PCM/dynamics tradeoffs remain. Original zero-update runtime-alias failure retained. | Inspect passed-band gradients and cross-bin phase representation, with a separate convergence/exposure rationale before any larger budget. Retain fixed objectives, absolute errors, every source exception and the original limiter/reference conflict. No promotion or phase-family ceiling from this calibration. |
| [P66: phase transport and support](phase-transport-p66.md) | Completed diagnostic, zero updates. 95.92–96.98% of pooled HF correction power lies in retained bins; native music regressions from P65 remain. Native-support constraint passes 2,270,400 bin memberships and 40 exact-output controls, proving interface feasibility rather than improvement. Limiting causes a separate identity-reference floor. Parseval fixture rounding failure retained in the report. | Verify the actual-fusion reconstruction objective for this branch, then register equal broad/support training controls with original-reference direct targets. Address passed-band prediction and representation separately. Do not call masked raw changes a native gain, remove DSP wholesale, or erase timing failures. |
| [P65: frozen-band phase calibration](band-phase-p65.md) | Both 512-update endpoints complete. Small common-loss/history gains; native music MR +0.000661% / +0.000735%, with 7/8 and 4/8 adverse sources. Native HF changes are tiny in absolute PCM units. Cost maximum 3.026458 ms is below 5 ms but exceeds one 44.1 kHz hop. Invalid import and unused-build-alias completion failure retained and audited. | Diagnose native phase-transfer support and the head's missing static cross-bin phase information before another training study. Do not enlarge budget unchanged, reject all phase models from 512 updates, or claim quality/runtime qualification. |
| [P64: codec and complex-error attribution](band-attribution-p64.md) | Completed diagnostic, no training. Native MP3 magnitude gets closer but phase-interaction cost increases; 96.19% / 96.52% of that increase is the symmetric magnitude factor. AAC differs. Original 43 band late hops retained; 37 have stage service below the hop period. Two invalid execution/numerical attempts retained. | Test a magnitude-preserving phase correction on TRAIN-role data with zero-correction control and native correspondence; separately instrument actual worker wake/queue behavior. Do not repeat unchanged training, infer phase-only causation, remove DSP wholesale or retry timing to pass. |
| [P63: fresh matched band training](band-training-p63.md) | All six endpoints and full 160-case exposed-source recheck complete. Native MR improves over both fresh controls in both seeds; further-study criterion met. HF PCM/dynamics, source and AAC regressions remain. Original timing fails: 12.734208 ms band call, 26 / 17 late completions. StorageFull recovered with all failed evidence retained. | Diagnose codec/fidelity tradeoffs and scheduling/fallback under fixed controls. No unchanged retraining, retrospective thresholds, timing retries to pass, or promotion without independent/listening/device evidence. |
| [P62: band TCN feasibility](band-tcn-p62.md) | Diagnostic; no training. 171,137-parameter band graph passes nonzero ONNX/native parity and compute <5 ms across its 13,000 scored hops, but paced completion fails twice, max 3.622951 ms late. First native preflight rejected 6,048 allocated versus 12,096 required state values; corrected diagnostic loader follows validated graph shapes. | Matched fresh training with common source exposure/budgets, separate representation/capacity conclusions and unchanged original-reference scoring. Investigate wake/worker recovery; do not retry timing to hide failures or promote untrained weights. |
| [P2: matched causal backbones](causal-training-20261012.md), [seed review](causal-p2-review-20261012.md) | Not qualified. Six fresh 4,096-step runs improve on a matched fresh control but do not establish an overall win over the historical checkpoint; weak high bands receive excess generation. Unequal historical budgets are not architecture evidence. | Match budgets and directly constrain reference-relative weak-band generation while measuring recovery. |
| [P3: weak-band continuation](weak-band-study-20261012.md) | Not qualified. Both seeds reduce excess generation but retain restoration/fidelity tradeoffs. | Show spectral restoration, not merely reduced enhancement, with identity controls. |
| [P4: bidirectional energy](balanced-restoration-study-20261012.md) | Not qualified. Six runs improve energy recovery but regress other fidelity measures. | Separate energy, shape and phase effects under one common evaluation. |
| [P5: amplitude context](envelope-study-20261012.md) | Diagnostic. Six short/tiled/past-context runs do not give a consistent amplitude-quality win; the amplitude probe is not an audio deployment artifact. | Demonstrate effective context use and final-output fidelity, not a single transient metric. |
| [P6: envelope/shape factorization](factorized-envelope-study-20261012.md) | Not qualified. Six matched runs reduce some raw spectral errors while sacrificing energy recovery; final output does not improve consistently. | Preserve energy and shape together and validate actual DSP output. |
| [P7: additive energy](energy-coordinate-study-20261012.md), [objective audit](energy-objective-audit.md) | Not qualified. Four runs and 890 native replays improve mean energy recovery but worsen shape/transients, especially naturally weak bands. | Correct weak-band optimization behavior without tuning to the known recordings. |
| [P8: linear reconstruction](linear-reconstruction-study.md), [optimization audit](linear-optimization-audit.md) | Not qualified. All selected checkpoints are step zero; first-step energy overshoot prevents either objective beating the initial common score. | Verify update scale and reference-correct behavior before another full run. |
| [P9: shape coordinates](shape-coordinate-study.md) | Not qualified. Six runs and 2,136 native replays: small raw-loss gains still damage identity material. | Establish direct restoration and identity preservation in native synthesis. |
| [P10: rendered-output supervision](rendered-restoration-study.md) | Not qualified. Pilot plus six 2,048-step runs reduce damage but all arms select step zero; preservation pressure and generalization remain unresolved. | Separate expressivity, fitting and cross-recording generalization. |
| [P11: fixed-set fitting](fixed-fit-diagnostic.md) | Diagnostic. Eight runs and 90 replays show direct-fit headroom and network fitting ability, not identity/generalization success. | Use broader independent recording coverage; do not present fitted-crop gains as deployment quality. |
| [P12: subset scaling](subset-scaling-study.md) | Not qualified. Six runs and 330 replays: broader data reduces regression, but longer fixed-crop fitting worsens development fidelity. | Change actual source-time coverage, with matched update and exposure controls. |
| [P13: crop coverage](crop-coverage-study.md) | Not qualified. Four runs and 300 replays: eight-position sampling helps versus fixed crops but still trails initialization. | Address preservation and cross-recording failures, not only crop count. |
| [P14: loss/synthesis audit](loss-scale-audit.md) | Diagnostic. Weak-band errors persist in Rust DSP and some grow during overlap-add; proxy-only scoring is insufficient. | Verify synthesis-stage attribution and calibrated absolute errors. |
| [P15: band interventions](band-transfer-study.md) | Diagnostic. Cross-band spill is measurable; disabling a band also removes restoration gains. | Demonstrate a reconstruction mechanism that preserves useful gain and limits spill. |
| [P16: spectral consistency](spectral-consistency-study.md) | Not qualified. Four runs and 300 replays disagree across seeds; one seed regresses in both objective terms across the training bank. | Identify an optimization or representation cause; do not promote the better seed alone. |
| [P17: lower learning rate](consistency-learning-rate-study.md) | Not qualified. Four continuations and 60 replays improve training mostly through identity preservation; paired high-band detail does not improve consistently. | Show spectral recovery across recordings, not lower aggregate loss alone. |
| [P18: extended continuation](consistency-followup-study.md) | Not qualified. Both 2,048-step continuations and 1,246 replays improve training but regress development music; the 32-recording subset misses blues. | Correct coverage with a matched design; unchanged continuation is not justified. |
| [P19: broader music](music-coverage-study.md), [failure analysis](coverage-failure-analysis.md) | Not qualified. 32 versus 253 recordings, four runs and 1,246 replays: broader data reduces some regression, but neither budget passes across both seeds. Cross-band spill and recording tails remain. | Address the measured synthesis/tail mechanism and preserve all recording-level counterexamples. |
| [P20: restoration heads](restoration-head-study.md) | Not qualified. Six matched fresh trajectories and 2,314 replays: alternative heads regress; optimization scale and weak-band tails remain. | Validate gradient scale and weak-band response before treating representation as a cure. |
| [P21: capacity calibration](capacity-calibration-study.md) | Calibration rejected; longer comparison did not start. A short calibration is not a capacity ceiling. | Pre-register an adequate matched capacity budget and fidelity controls. |
| [P22: latency-first capacity](latency-capacity-study.md) | Not qualified. Up to 11.92M parameters, two seeds, 512 updates: compute passes, identity damage outweighs small restoration gains. | Full matched budgets may test capacity; these short runs cannot reject large architectures generally. |
| [P23: full capacity](full-capacity-study.md), [outlier audit](capacity-outlier-audit.md) | Not qualified. 129,536 updates and 4,450 native replays: lower train loss does not pass quality gates. One weak-high-band case dominates relative music risk; absolute-error rankings differ. | Correct the measured generation mechanism while reporting both relative and calibrated absolute errors. |
| [P24: generation budget](generation-budget-study.md) | Not qualified. Four configurations, two seeds, 16,192 steps each, 9,078 native roles: weak-band risk improves but waveform/identity errors and deadlines still fail. Original frontend parity failure is retained alongside corrected same-observation parity. | Explain proxy/frontend differences; verify full-residual behavior and native output. |
| [P25: native/coverage audit](context-deployment-audit.md) | Diagnostic. The finite bank gives only 482 seconds of unique music supervision; zero old budget still leaves a residual. | Use actual broad source-time exposure and a budget that covers the entire generated residual. |
| [P26: broad coverage × budget](broad-budget-study.md) | Not qualified. Eight 16,192-step runs remain near identity DSP. All 560,000 compute calls are below 5 ms but per-hop deadlines still fail. | Diagnose decoder/gradient mechanisms; do not scale the same 640-wide route again without new evidence. |
| [P27: decoder collapse](head-collapse-audit.md) | Diagnostic. Negative GELU saturation is localized on fixed crops; oracle spectra retain headroom. The 640-wide scaling route is retired, not all large models. | Validate a small mechanism change before expanding capacity. |
| [P28: small mechanism controls](small-mechanism-study.md) | Not qualified. Four configurations × two seeds × 2,048 updates: no screen pass; no GELU collapse on these crops, yet outputs remain near identity DSP. Five service overruns and 32 paced misses persist below 5 ms. | Directly test the target-supervision path instead of assuming activation or capacity is sufficient. |
| [P29: direct spectrum](direct-spectrum-study.md) | Diagnostic / not qualified. Eight endpoints and 320 native roles improve high-band energy and residual size, but complex, transient and final PCM fidelity do not improve together. | Diagnose amplitude/phase coupling with the original clean reference; fitted crops are not independent evidence. |
| [P30: amplitude/phase swaps](phase-swap-audit.md) | Oracle diagnostic only. 1,320 native roles: reference phase helps PCM; reference amplitude with predicted phase can hurt it. Fusion also restricts reference-assisted recovery. | Implement a deployable mechanism; do not count target-assisted swaps as model improvement. |
| [P31: phase coordinates](phase-coordinates-study.md) | Not qualified. Eight endpoints, 320 roles and 560,000 hops: amplitude gains do not establish phase/PCM restoration; Cartesian residuals remain near zero without saturation. Nine >5 ms calls and 79 paced misses. | Explain optimization/target conflicts on small fixed controls before changing capacity. |
| [P32: spectrum-first MR](spectrum-priority-study.md) | Diagnostic / not qualified. Six 1,024-step runs: added MR improves fitted music spectra by 2.02–2.35%, with dynamics/PCM tradeoffs; primary MR weakens speech. 91 of 420,000 calls exceed 5 ms. | Test matched broad exposure and both corpora; fitted gains alone do not generalize. |
| [P33: broad spectrum](broad-spectrum-study.md), [diagnosis](broad-spectrum-diagnosis.md) | Not qualified. Four fresh 16,192-step trajectories: no added-MR music advantage; speech means improve with worse dynamics. Two calls exceed 5 ms. | Attribute objective scaling and fusion before another MR-weight sweep. |
| [P34: small risk balance](risk-balance-study.md) | Diagnostic / not qualified. Compressed risk and identity reweighting motivate broader controls; small-crop improvements do not establish generalization or complete quality. | Separate compression from identity weighting and evaluate broader matched exposure. |
| [P35: broad risk](broad-risk-study.md), [temporal diagnosis](risk-temporal-diagnosis.md) | Not qualified. Spectral gains coexist with dynamics/identity regressions; changing compression and identity weight together confounds attribution. | Complete the compression × identity-weight factorial before assigning the cause. |
| [P36: factorial attribution](risk-attribution-study.md), [DSP boundary review](dsp-model-boundary-review.md) | Not qualified. Both new arms finish two 16,192-step seeds. Compression alone retains spectral gains, but dynamics/identity gates still fail. | Isolate fusion and conditioning with frozen models rather than assume DSP must be removed wholesale. |
| [P37: fusion boundaries](fusion-boundary-audit.md) | Not qualified. Eight interventions, two seeds, 2,848 reused-validation replays: removing magnitude fusion slightly helps means, but identity/local-band regressions remain. Supplemental 120,000-hop timing passes do not erase other runs' failures. | Test a specific training/deployment interaction; keep phase blend and gate attribution separate. |
| [P38: detector conditions](detector-condition-study.md) | Not qualified. Four 16,192-step CPU trajectories: fixed cutoff/active worsens music MR by 0.195% / 0.558% versus same-path controls; raw predictions already regress. Neither current nor phase-only path passes. Across 280,000 hops: max 5.411 ms, two ≥5 ms, 11 service overruns, 27 paced delays. | Retain native conditioning. Investigate objective/representation conflicts and timing order/load independently; no unchanged fixed-condition rerun. |
| [P39: objective gradients](objective-conflict-audit.md) | Diagnostic only. Both frozen small models show opposed parameter gradients concentrated in the shared encoder, despite mostly aligned high-band output-coordinate gradients. Above 16 kHz, the dB-only chain also reverses in the encoder; removing phase alone does not address it. No update or quality gain is claimed. | Attribute band/example contributions and encoder conditioning before changing losses or architecture; do not delete phase supervision on this evidence. |
| [P39: balanced timing](interleaved-timing-audit.md) | Runtime target failed: 160,000 balanced-order hops, three ≥5 ms calls, eight service overruns and 119 paced delays; max compute 9.280 ms. It does not change P38 quality qualification or certify real-device callbacks. | A timing change needs the same balanced endpoint/stimulus control and all failures retained. |
| [P40: update directions](update-direction-audit.md) | Diagnostic / not qualified. Stored Adam lowers total loss on 32/32 local probes but worsens complex error on 26/32 and identity MR on 27/32. The full amplitude/complex bisector improves both at radius 0.001 but all five spectrum/fidelity checks on only 16/32; at 0.01, only 15/32. | Add identity/dynamics protection and different-draw transfer controls before a matched small-model training study; a local bisector is not a complete optimizer recipe. |
| [P40: derivative control](update-direction-audit.md) | The first recomputed-warmup central slopes cannot validate the graph's detached-history derivative. A separate fixed-history check reduces discrepancies and agrees in sign, while retaining float32 cancellation counterexamples. A separate float64 probe reduces the largest mismatch from 32.3% to 0.0122%, without changing any loss. | Keep full warmed-model response distinct from graph finite differences; inspect precision without changing targets or deleting the original evidence. |
| [P40: CPU attribution](cpu-time-attribution.md) | Diagnostic / not qualified. 160,000 hops have max 2.986 ms and no >=5 ms calls, but two service overruns and 97 paced delays. Among 72 probe-on late hops, 55 start after the deadline; CPU remains <=0.685 ms for those hops. Prior >=5 ms failures remain unexplained. | Measure actual worker/queue scheduling and fallback; do not infer a production fix or erase the historical tail from a passing compute run. |
| [P41: guarded transfer](guarded-transfer-audit.md) | Diagnostic / not qualified. Simultaneous first-order guards improve local all-five descent to 19/32 at radius 0.001, but recording-disjoint training transfer reaches only 3/32; amplitude improves on 16/32 transfer batches. Fixed-history identity MR still increases on 9/32 finite steps. No new trained weights or architecture ceiling claim. | Test multi-batch gradient estimation and finite-step preservation with separately frozen transfer draws before a matched training proposal. Strict improvement counts are descriptive, not audibility or universal per-step acceptance thresholds. |
| [P42: pooled updates](pooled-update-audit.md) | Diagnostic / not qualified. Strict pooled guards accept only 2/32 updates. The fixed 0.1% policy accepts 17/32, but transfer amplitude improves on 4/17 and MR on 5/17, despite paired HF PCM RMS improving on 14/17. No-ops are reported separately. | Test spectrum-led directions rather than an equally normalized amplitude/complex bisector; retain phase/fidelity checks and all fixed-radius controls. Do not repeat unchanged pooling or shrink steps until a tolerance passes. |
| [P43: spectrum-led directions](spectral-priority-update-audit.md) | Positive spectrum diagnostic / not qualified. At radius 0.001, transfer amplitude improves on 28/32 and MR on 29/32, but complex/dynamics/identity regressions remain. Strict policy accepts none; 0.1% policy accepts 8/32, with spectrum improvements on 8/8 and raw identity PCM error increases on 8/8. | Calibrate preservation using absolute and relative error before sustained matched small-model training. Do not tune thresholds to these cases, count 24 no-ops as gains, or infer quality/convergence from a reversible step. |
| [P44: PCM calibration](pcm-fidelity-calibration.md) | Measurement complete / not qualification. On 160 source-time-disjoint TRAIN crops, mean identity RMS is 428 / 667 times clean-feature roundtrip error; worst RMS is 7.939e-5 / 2.559e-4, with low-band changes. Numerical synthesis noise does not explain current identity damage. | Retain per-example absolute errors and relative spectra. Test fixed-anchor cumulative protection; never waive these failures as precision noise or choose a budget from their scores. |
| [P45: anchored spectrum pilot](anchored-spectrum-pilot.md) | Complete / not qualified. All eight 128-attempt trajectories and raw rechecks finished. The 16-bit policy accepts only 2 / 3 updates; 20/24-bit arms accept none. Music MR gains are only 0.00403% / 0.00646%. Low-band displacement peaks block 125/128 attempts per seed, including many corrections that reduce original-reference error. Adam improves spectra more but retains complex/dynamics and seed-dependent identity tradeoffs. | Replace the policy's conflation of output change with degradation: develop original-reference constraints and corresponding direction gradients, with separate clean-identity protection. Preserve P45 as failed; no threshold relaxation, unchanged longer rerun, no-op recovery credit or capacity-ceiling claim. |
| [P46: reference preservation](reference-preservation-pilot.md) | Completed twelve x 128 attempts and 22 endpoint reviews. Both methods accept 6/5, 2/2, 0/0 updates at 16/20/24 bits. Music MR improves about 0.06-0.07% at 16 bits, but all eight changed endpoints fail reference preservation on reused-TRAIN review examples. Added mean-MSE projection does not increase acceptance. | Original-reference policy permits more movement than displacement caps, but mean constraints do not control individual peaks or transfer. Retain no-ops, speech regression, identity and low-band counterexamples. Diagnose output coupling and the auxiliary-budget surrogate before longer training; no promotion or architecture-ceiling claim. |
| [P47: output coupling](output-coupling-audit.md) | Diagnostic / not qualified. Fourteen frozen endpoints plus sixteen input-band controls finish all 32 reused-TRAIN batches with exact full-score reproduction. Removing low4k updates retains 99.50-99.74% of changed candidates' music MR gains and removes same-ruler low4k failures, but identity/complex failures remain. Budget-only ablation admits 51 extra recorded attempts, not a new trained trajectory. | Low-bin changes dominate current low-band update energy; input bypass also discards useful low-band correction. Test a matched small adapter with isolated output support and real-output preservation, not a blanket band closure or larger unchanged run. Budget score depends on internal coordinates; keep it separate from restoration quality. |
| [P48: isolated spectral adapter](spectral-adapter-pilot.md) | Complete / not qualified. Four x 128 actual updates, six frozen raw reviews and 560 native roles. High support reduces low4k failures to 0/0 at 16 and 20 bits, but nine per seed remain at 24 bits. Music MR gains persist while identity/complex/dynamics regress and the common total objective worsens. All 52,000 final compute hops stay below 5 ms; nine paced delays remain. The original preflight ABI-metadata failure is retained separately. | A useful first-step direction overshoots at the actual Adam displacement even on its fit data; fixed 0.001-scale probes descend locally but do not consistently transfer to the guard. Calibrate parameter-to-output update scale before longer training, rather than repeating the same rate, removing phase, loosening known-case rulers or declaring a capacity ceiling. Retain exact runtime ABI markers and separate study metadata. |
| [P49: adapter update scale](adapter-scale-calibration.md) | Complete / calibration only. All 64 full Adam steps overshoot; both scaled controls descend on fit. Backtracking guard totals improve/worsen/near in 18/42/4 probes versus 35/16/13 for fixed 0.001. Fixed high support passes 16/20-bit preservation, but retains 24-bit identity and complex/temporal counterexamples; spectral gains are tiny. Receipt suffix failure occurred after proposal freeze and before guard scoring; corrected review-only recovery preserves all original proposals and failure evidence. | Do not equate largest fit-admissible step with transferable restoration or infer cumulative training from reset first steps. Small absolute PCM changes also prevent relative weak-band regressions from becoming an automatic rejection. Next test accumulated small high-support updates with fixed budgets and globally source-disjoint review; retain all rulers and frozen endpoints. Test actual review receipt creation/resume, not just backtracking math. |
| [P50: cumulative small adapter updates](adapter-continuation-pilot.md) | Complete / positive spectral diagnostic, not qualified. Four x 128 actual updates, all raw/native reviews: raw music MR improves 0.0030-0.0091%, native MR 0.0037-0.0109%, and common loss decreases. Reset slightly improves spectra more but generally adds identity drift. All 16-bit rulers and review low4k rulers pass; each seed-13 arm retains one 24-bit fit-low4k peak failure. Identity fails at 20/24 bits and complex/dynamics tradeoffs remain. Across 52,000 compute hops, max 1.965 ms with no >=5 ms or compute service overruns, but two paced delays (max 3.753 ms) persist. | First-step preservation does not guarantee cumulative preservation. Inspect clean/compressed adapter-feature responses and band contributions with the now-frozen encoder and calibrated updates; distinguish this from the earlier shared-encoder gradient audit. Keep absolute PCM and native identity-DSP controls. Do not promote, loosen thresholds, repeat unchanged long training or declare a capacity ceiling. Scheduling needs an independent measured fix. |
| [P51: adapter response separation](adapter-response-audit.md) | Complete / useful diagnostic, not qualified. Eight analytic heads and 640 new native roles: separated heads retain 76-83% of P50 raw music MR gain while reducing 55-79% of its added mean music identity RMS error. Gains remain tiny and some parent spectral benefit is lost. Fit clean logit energy matches scalar controls, but physical-band response and actual identity PCM error do not; separated heads have higher mean music identity RMS than scalar controls. Identity/temporal failures remain, plus one scalar 24-bit fit-low4k peak counterexample. Across 104,000 measured hops, max compute 2.308 ms with five paced delays. | Align separation with physical high-band residual units and original-reference reconstruction before bounded small-model continuation. Preserve spectral supervision, unchanged small-step/scalar controls, all counterexamples and absolute PCM evidence. Do not claim equal audible fidelity from equal logit power, a capacity ceiling, independent generalization, new gradient training or release qualification. |
| [P52: physical preservation](physical-preservation-pilot.md) | Complete / not qualified. Six x 128 updates and 480 native roles: physical preservation reduces clean-music error but loses paired MR benefit versus both matched controls. Seed 13 regresses versus its parent on fit and review; speech preservation also regresses. All 16-bit and low4k rulers pass, while 20/24-bit identity failures remain. Fit attribution finds music supplies 99.985-99.991% of the physical term and weighted batch-gradient RMS is 2.19-2.67 times the logit term despite equal pooled norms. Across 78,000 hops, max compute 1.699 ms; one paced delay (0.447 ms). | Validate corpus contributions and batch-gradient scale with a fixed fit-only rule before another small-model comparison. Correct PCM units and finite differences do not establish balanced supervision. Do not infer intrinsic failure of reference targets, overfitting or a capacity ceiling, promote a preservation-only tradeoff, relax rulers or repeat the same penalty longer. |
| [P53: balanced preservation](balanced-preservation-pilot.md) | Complete / not qualified. Six x 128 updates and 480 native roles: corpus balancing reduces clean-speech HF4k MSE 12.53% / 11.89% versus P52 physical, but physical arms still lose paired music MR benefit against matched no-auxiliary controls. Seed 13 regresses on fit and review. All 16-bit rulers pass; 20/24-bit identity failures and one global-physical 24-bit fit-low4k peak failure remain. First-update attribution shows initial gradient RMS matching does not match Adam displacement. Runtime: four >=5 ms calls, max 7.403 ms, six hop service overruns and 14 paced delays across 78,000 measured hops. | Inspect actual post-Adam contributions in the frozen-feature adapter under fixed fit-only spectral controls; distinguish this from P43/P46 Euclidean projection and no-op gates. Separately instrument the actual worker/queue under production scheduling. Do not repeat unchanged penalties longer, relax rulers, scale capacity, retry timing to pass or infer a CPU/scheduling cause from wall stages. |
| [P54: common comparison and auraloss training](spectral-training-p54.md) | Complete / not qualified. Four matched 4096-step continuations finish at the fixed shared 1e-7 rate. On P55, native MR improves only 0.016-0.054% over inherited parents; auraloss does not beat matched common-loss arms. All four trail historical native MR by 2.23-2.44%. Timing: 52,000 hops, max 1.531375 ms, no >=5 ms, service overruns or paced lateness. | Do not repeat unchanged continuation, claim convergence from budget or erase prior timing failures. Isolate trained-adapter/decoder/full trainability, original-reference identity risk and actual optimizer history before a new bounded training protocol. |
| [P55: long-form source-disjoint review](longform-review-p55.md) | Complete objective review / not qualified. Twenty sources, 400 unique scored seconds, 160 cases per native path. New endpoints improve MR versus untreated 1.39-1.59%, but trail historical MR 2.23-2.44% and HF8k MR 3.05-3.32%; each loses MR on 12/20 sources. Auraloss adds no matched benefit. Clean fidelity improves; listening has no human ratings. | Preserve every source/codec/band counterexample and keep sources reserved. Longer source-disjoint evidence does not support a hidden overall spectral win; no universal baseline, artist-independence, regional coverage or perceptual claim. DSP slightly improves this set, so it is not the sole established bottleneck. |
| [P56: trainability attribution](trainability-audit-p56.md) | Complete / diagnostic only. All 48 one-step proposals and both starts measured on four fit/four recording-disjoint TRAIN calibration batches. Identity/paired adapter gradient norms are ~2x; decoder-only changes remain weak. Full scope exposes more reconstruction directions, but tiny 1e-7 transfer MR changes are near float32 resolution, with batch/amplitude counterexamples; larger rates and identity removal add preservation losses. Initial save-directory failure retained; v2 fixes it. | Test cumulative full-model versus adapter-only training with matched fresh Adam, unchanged identity/reference objective and equal fixed budgets; no parameter expansion or one-step capacity claim. Keep P55 reserved and reused scores labeled rechecks. |
| [P57: joint small-model training](joint-training-p57.md) | Complete / useful spectral gain, not qualified. Four x 4096 updates, raw/native reviews and P55 recheck complete. Full training reduces native MR 0.6228% / 0.6369% versus adapter controls, but remains 1.7735% / 1.5713% worse than historical weights; four/six sources regress versus control. Clean native MR rises 5.66% / 7.24%, full PCM error RMS increases 3.629e-6 / 5.922e-6, and dynamics worsens. Timing: 52,000 hops, max 2.238792 ms, no compute service overruns, one paced completion late by 0.468495 ms. | Attribute accumulated joint updates by band/source/stage before a changed constraint/objective protocol. Preserve identity, transient and all per-source failures; no automatic promotion, unchanged adapter repeat or capacity expansion. P55 is a recheck, and host timing does not certify devices. |
| [P58: joint-update attribution](joint-attribution-p58.md) | Complete / diagnostic, no new generator. Both seeds localize most native spectral gain and identity MR growth to 16+ kHz; raw dynamics already regresses. Thirteen sources per seed improve MR while worsening dynamics. The first audit incorrectly applied a fixed rounding tolerance after subtracting endpoints; failed registration/source retained and corrected original-score checks reproduce the decomposition. One P57 paced failure remains. | Test a distinct reference-anchored texture mechanism with original targets and all source counterexamples. Do not suppress the highest band, declare DSP the sole cause, fit known-case thresholds or claim independent testing. |
| [Conditional texture prototype](implementation-review-20261026.md) | Integration only / unqualified. Two frozen generators, eight critic updates each, four fit/four source-disjoint TRAIN calibration batches. Numerical tests and generator gradient paths pass; generator weights are unchanged. No useful texture-learning, restoration-quality, native runtime or listening conclusion. | Establish broader critic learning and calibration, then register matched generator training with the original direct/MR/complex/identity objectives. A realism-only generator reward is not reference-stationary; keep paired feature supervision and retained controls. |
| [P59: texture calibration](texture-calibration-p59.md) | Complete / prerequisite failed; zero generator updates. Both critics finish 1,024 updates on 205 fit recordings, 554.812 unique supervised seconds. All 61 calibration sources per seed favor phase-scrambled HF over the reference; time controls pass only 4/45 music and 1/16 speech. Ordinary prediction classification improves slightly. Initial preparation blocked 150/256 overlapping draws before training; corrected source/work isolation and failure evidence remain. | Do not launch unchanged generator training. Paired feature loss still penalizes false details, so classifier failure does not prove noise reward. Separate observed-band conditioning and structured negative exposure with matched random-feature controls. Pooled gradient scaling changes copied Adam displacement by about 25-26%; it does not establish restoration quality. |

## Earlier routes and operational failures

[P55: long-form source-disjoint review](longform-review-p55.md) completed all frozen
paths and generated the listening pack. Numerical outcomes and all counterexamples
are retained; region labels are unknown and several genres are absent. Prepared
listening materials are not human listening evidence.

The [P54 metric sensitivity audit](spectral-training-p54.md#metric-sensitivity-audit)
reproduces all 400 audited scores exactly but limits the common comparison to
14.75 seconds of scored music. Source weighting reverses seed 12's tiny MR ranking;
both seeds' exploratory source-bootstrap MR intervals cross zero. Historical
weights still have lower 12+ kHz band MR on these clips, while current models
improve other dimensions. Do not turn either ranking into an overall quality
verdict, select a favorable metric retrospectively, or repeat short-crop evaluation
as independent evidence. Longer fresh-source spectral and blinded listening
evidence is needed; this audit changes no running training or promotion rule.

| Evidence | Unresolved or unsuccessful result | Required control before revisiting |
| --- | --- | --- |
| [Original run](native-training-20261009.md), [loss audit](loss-audit-20261010.md), [follow-up](optimization-followup-20261010.md), [native review](native-validation-20261010.md) | Completing the original 200 epochs does not settle spectral restoration or deployment qualification. | Compare paired original references, untreated input and identity DSP under common scoring. |
| [V4 architecture](optimization-20261011.md), [V5 goal review](goal-refinement-20261011.md), [V6 deployment continuation](deployment-refinement-20261011.md) | Complex reconstruction, calibration and proxy matching yield mixed quality; no general restoration claim. | Separate amplitude/phase and actual Rust output; retain recording-level regressions. |
| [Architecture research](architecture-research-20261011.md), [matched study](architecture-study-20261011.md), [causal context](causal-context-20261011.md) | Lower validation loss and past-context experiments do not establish a balanced quality win. | Match representation, capacity, budget and effective context; test streaming costs. |
| [V7 MR reconstruction](multires-reconstruction-20261011.md) | Two four-epoch runs with real warmup have mixed improvements; neither replaces the baseline. | Isolate objective changes and measure spectral recovery plus preservation. |
| [DSP gain calibration](gain-calibration-20261011.md) | Ten-coefficient regression fits better but actual high-band recovery regresses. | Evaluate final reconstruction, not coefficient-fit error. |
| [Phase reconstruction](phase-reconstruction-20261011.md) | Waveform and some high-band gains still fall short of balanced music restoration; opt-in only. | Validate all spectral/identity/stereo tradeoffs and listening. |
| [Baseline audit](baseline-generalization-20261012.md), [limiter study](limiter-study-20261012.md) | Identity DSP exposes limiter/gain distortion. Baseline overfitting is not established, and a safer limiter is not proof of restored source audio. | Compare original unclipped reference and identity-through-DSP explicitly. |
| [Architecture reset](architecture-reset-20261011.md), [prototype stage](causal-prototypes-20261011.md), [inpainting objective](inpainting-objective.md) | Research proposals, oracle diagnostics and tiny-set fitting do not qualify weights. | Deployable causal model, complete matched training and native rechecks are required. |
| [P24 retained parity failure](generation-budget-study.md) | Original native frontend mismatch is an invalid proxy-parity conclusion, not evidence that the corrected same-observation check failed. | Preserve the original artifact; separately identify observations, source hashes and corrected measurement. |
| [P37 snapshot resource](fusion-boundary-audit.md) | Supplemental import exposed omitted `parity_policy.json` in the original frozen snapshot. Resource evidence was added without rewriting registration; corrected preflight matched the original scores. | Register non-Python runtime resources and verify standalone snapshot imports before execution. |
| [P36/P38 execution notes](detector-condition-study.md) | Historical Metal failure did not block these CPU runs. Pause/reboot is an execution event, not model failure. | Verify optimizer/history continuity and input/source hashes; do not relabel CPU runs as Metal training. |
| [P26 registration](broad-budget-study.md) | The initial registration omitted `native_count` required by final analysis; the first trajectory stopped at step 256. The original directory and `superseded.json` remain. | Validate downstream analyzer fields before training; the v2 registration fixes the contract, not model quality. |
| [P29 launcher and preflight](direct-spectrum-study.md) | A supervisor used the wrong virtual-environment interpreter and exited before importing PyTorch; no training occurred. A separate preflight unnecessarily depended on the old P10 cache. Both failed attempts remain recorded. | Bind the intended interpreter and current cache explicitly; retain `supervisor-attempt-1.json` and distinguish corrected preflight from training evidence. |
| [P33 coverage registration](broad-spectrum-study.md) | A training-only coverage calculator rejected validation rows before training. | Use role-aware coverage accounting; preserve the first attempt and identify v2 separately. |
| [P38 sleep assertion](detector-condition-study.md) | Initial `caffeinate` assertion failed without blocking CPU training. After reboot the assertion worked and checkpoint continuity was verified. | Check process and assertion state separately; an assertion failure is neither a model-quality result nor proof training stopped. |
| [P37 codec environment](fusion-boundary-audit.md) | System FFmpeg lacked x265; a process-local fallback supplied the required encoder. | Record the exact executable and codecs; do not claim the system installation was repaired. |
| [P41 local regression environment](guarded-transfer-audit.md) | First full suite: 667 passes, two mono/stereo preprocessing failures from default FFmpeg 9.0.1 referencing missing x265 ABI 216. The installed FFmpeg-full 9.0.2 is used for the scoped follow-up; original logs remain. | Verify executable startup and required encoders before preprocessing. A process-local PATH does not repair global Homebrew links or authorize regenerating frozen pairs. |
| [P45 execution preflight](anchored-spectrum-pilot.md) | Original run stopped before its first saved checkpoint: column sample rates caused an extra batch dimension in the low-band measurement. A separate candidate preflight reproduced it; no trained endpoint resulted. | Retain original source/traceback, reshape rates to `[batch, 1]`, test both rate layouts and preflight every real-data branch. The v2 run keeps the original schedule and budgets. |

## Evidence retention and future entries

Each linked report is the authoritative detailed record for its experiment, including
per-seed and per-recording failures. This index consolidates routes rather than
inventing missing measurements. Local `data/runs/` registrations, assessments,
raw native reports and checkpoint receipts remain the auditable evidence. Cleanup
must preserve them. If an old report lacks an independent-test or listening result,
that evidence is missing; it must not be inferred from the index.

For a new failed validation, add a dated section to the experiment report and a row
or update here with: status; exact comparison and budget; failed rule and metric;
all counterexamples; relative and absolute magnitude where relevant; runtime and
parity status; local evidence/endpoint hashes; what remains untested; and a concrete
reason a future repeat could answer a different question.
