# Training scripts index

Scripts under `training/scripts/` fall into three operational tiers. Module
files in `training/{models,evaluation,data}/` remain in place because cross-study
imports and contract tests depend on them directly.

## 1. Active P107–P123 envelope, hole-fill, stereo & ABX pipeline

- `run_envelope_p108.py` — P108 causal half-ERB envelope training vs per-bin control
- `run_envelope_p109.py` — P109 deficit target and 25% identity clean-preservation training
- `run_envelope_native_p110.py` — P110 native `.sxenv` correspondence and SmoothKnee verification
- `run_envelope_gate_p111.py` — P111 `[0, 6] dB` soft fill gate calibration and evaluation
- `run_envelope_fresh_p112.py` — P112 fresh electronic panel evaluation
- `run_envelope_scale_p113.py` — P113 scaled multi-genre training and 24-work panel evaluation
- `diagnose_envelope_p114.py` — P114 error decomposition and electronic panel reservation
- `run_envelope_diverse_p115.py` — P115 rights-accepted expansion training (arm A / arm B)
- `run_bounded_context_p116.py` — P116 staggered bounded-context deployment (`context_period_frames = 256`)
- `run_envelope_carried_p117.py` & `run_long_evaluation_p117.py` — P117 carried-state control and 64-s evaluation
- `run_confirmation_p119.py` — P119 confirmatory evaluation on 32 newly reserved works
- `calibrate_stereo_gate_p120.py` & `diagnose_stereo_fill_p120.py` — P120 rule-based treble stereo diagnostics
- `run_stereo_ms_p121.py` & `diagnose_stereo_learned_p121.py` — P121 causal mid/side GRU training and evaluation
- `diagnose_hole_fill_p122.py` — P122 retained-band hole filling evaluation and native check
- `build_abx_p123.py` — P123 27-trial blinded ABX + closer-to-reference listening pack builder
- `score_abx_p123.py` — Offline binomial scorer for exported `soundex-p123-abx-v1` responses against an answer key
- `archive_checkpoints.py` — Non-destructive checkpoint vault archiver (`data/preserved/*`) and global SHA-256 ledger verifier

## 2. Core training, export & CI checks

- `check_documentation.py` — CI verification for English Markdown, relative links, and P-series registry coverage
- `check_rust_parity.py`, `validate_model_contract.py`, `validate_realtime_bench.py` — Native Rust and ONNX contract gates
- `bench_context_worker.py` — Paced real-time worker benchmark harness
- `data/` & `catalog` helpers (`verify_expansion_rights.py`, `build_dataset.py`, etc.) — Rights-gated curation and manifests

## 3. Historical study runners (`P1`–`P106`)

Earlier study scripts (`run_*`, `review_*`, `audit_*`, `trace_*`, `summarize_*`,
`prepare_*`) correspond to archived runs documented in
[research status](../../docs/research.md) and
[failed/unqualified experiments](../../docs/failed-experiments.md).
