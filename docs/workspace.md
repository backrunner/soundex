# Workspace layout

Keep source code, optional source indexes and documentation in Git. Local audio,
generated pairs and experiment state live under the ignored `data/` directory:

```text
crates/                    Rust runtime, DSP and CLI
docs/design/archive/       Historical design plans and audit baselines
models/                    Release model artifacts and their provenance
training/
  configs/                 Reproducible model/data/training profiles
  data/                    Import, audit, degradation and sampling code
  models/                  Python model definitions
  evaluation/              Evaluation implementation
  scripts/                 Executable workflow tools
  source_catalogs/         Public source documentation; acquisition indexes stay local
  tests/                   Training and export contract tests
  .venv/                   Local Python environment (ignored)
  .tools/bin/              Local FFmpeg symlink (ignored)
data/                      Local artifacts, all ignored
  raw/{music,speech}/
  processed/{music_library,speech_library}/
  source-discovery/         Candidate metadata; not approved training data
  catalogs/                Local input and final audited selection catalogs
  evidence/                Publisher/acquisition receipts and historical surveys
  reports/                 Quality, inventory and cleanup receipts
  maintenance/             Local deletion inventories and retention checks
  research/                Read-only upstream source snapshots; not vendored code
  runs/<run-id>/           Frozen config, source, logs and checkpoints
  archive/runs/            Inactive historical runs and unique audit checkpoints
```

`training/outputs` is a local compatibility symlink to `data/runs`, preserving
references in historical immutable manifests. New runs should use `data/` paths.
Retained survey receipts are historical evidence, not an approved source catalog.
Only the current audited catalog selects training inputs.
The completed [P33 broad spectrum study](studies/broad-spectrum-study.md) is under
`data/runs/broad-spectrum-p33-20261020/`, including frozen update sequences,
source dependencies, four final endpoints, native reviews and 280,000 timing hops.
`evaluation-20261021/` verifies 731 evidence files and records per-recording
spectral comparisons, regressions and timing tails. The completed preflight is under
`data/runs/broad-spectrum-p33-preflight-20261020-v2/`; the earlier preparation-only
attempt remains as failure evidence. P32 stage attribution and scheduling
comparisons are separately retained in `data/runs/spectrum-stages-p32-20261020/`
and `data/runs/scheduling-p32-20261020/`. No historical run is overwritten.

The completed [P32 spectrum-first study](studies/spectrum-priority-study.md) is under
`data/runs/spectrum-priority-p32-20261020/`, with frozen source/configuration and
six frozen endpoints, native reviews and 420,000 timing hops. The post-run
`evaluation-20261020/` summary verifies 307 hash bindings and retains per-record
regressions and all timing overruns. Its independent preflight, reference checks and isolated
FFmpeg test environment are under `data/runs/spectrum-priority-p32-preflight-20261020/`.
No original audio or local experimental checkpoints are published.

The completed [P31 phase/coordinate study](studies/phase-coordinates-study.md) is under
`data/runs/phase-coordinates-p31-20261019/`, with frozen source, registration,
supervisor exit records and all eight checkpoints. The read-only assessment and
mechanism diagnostics are in its `evaluation-20261020/` subdirectory. Its separate four-step preflight is under
`data/runs/phase-coordinates-p31-preflight-20261019/` and passed all 160 native roles.
These are training diagnostics, not production weights or independent quality evidence.

The completed [P30 phase-swap audit](studies/phase-swap-audit.md) is under
`data/runs/phase-swap-p30-20261019-v2/`, with frozen source/configuration, all
reference-assisted native reports and completion integrity evidence. These are
training-only oracle diagnostics, not deployable model artifacts.
The completed [P29 direct-spectrum diagnostic](studies/direct-spectrum-study.md) lives under
`data/runs/direct-spectrum-p29-20261019/`, with frozen source, registration,
validation receipts, completion audit and successful supervisor exit. Its fixed crops are training
materials even in legacy review directories named `development`.
The completed [P28 small-model study](studies/small-mechanism-study.md) lives under
`data/runs/small-mechanisms-p28-20261019/`, with committed frozen source,
`study/progress.json`, `pipeline.log` and `supervisor.json` recording successful exit.
`completion-audit-20261019.json` records the final artifact integrity check.
Its separate discarded preflight is under `data/runs/small-mechanisms-p28-preflight-20261019/`.
The [P27 mechanism audit](studies/head-collapse-audit.md) remains under
`data/runs/head-collapse-p27-20261019-v2/`. The completed P26 large-model route is
retired from further training; `data/runs/broad-budget-p26-20261017-v2/` retains
the frozen source, complete checkpoints, exports and review evidence. Earlier runs are indexed in
[research history](research.md) and [native-lossless training](studies/native-training-20261009.md). Retired Slakh audio/pairs
have been removed; their historical manifest and recipe receipts remain under
`data/evidence/retired-corpora/`. Historical generated audio, duplicate periodic
checkpoints and unused tool/cache copies are removed with deletion receipts.

The earlier [V5 experiments](studies/goal-refinement-20261011.md) use
`data/runs/{calibrated,circular}-continuation-20261011/`; their frozen source,
resolved config, best/final checkpoints and logs remain local. Export/parity,
development and recording-held-out comparisons, metric diagnostics, listening WAVs
and resource receipts are under `data/reports/goal-refinement-20261011/`.
The listening score sheet is unfilled; generated listening files are not listening evidence.

The [V6 deployment-aware continuation](studies/deployment-refinement-20261011.md)
uses `data/runs/deployment-continuation-20261011/` and
`data/reports/deployment-refinement-20261011/`. These contain the frozen source,
resolved configuration, local checkpoints/export, validation and stream comparisons,
proxy diagnostics and resource receipts. Training audio and experimental weights
remain outside Git.

The [architecture study](studies/architecture-research-20261011.md) keeps a frozen source
under `data/runs/architecture-study-20261011/source/`, matched configs/checkpoints
under `experiments/{polar-small,shape-small,shape-large}/`, and evidence under
`data/reports/architecture-study-20261011/`. The matched V6 control is reused with
a fresh CPU validation/export/parity check. `progress.json` tracks training/export;
`delivery-progress.json` tracks the subsequent Rust quality and cost checks.
The [completed study report](studies/architecture-study-20261011.md) records the selected
hash, quality tradeoffs and measured budgets. Local blind-listening materials are
under `data/reports/architecture-study-20261011/listening/`; their score sheet is
unfilled and does not establish a listening pass.

Run the optional source audit before generating codec pairs:

```bash
cd training
python scripts/audit_library.py --catalog ../data/catalogs/candidates.jsonl \
  --output-dir ../data/reports/music-quality
```

The tool fully verifies/decode-checks each recording, reports RMS, DC, peak,
full-scale runs, silence and sampled spectral power, and writes `accepted.jsonl`.
Flagged recordings are held for review; intentional distortion is not automatically
a recording defect. Narrow bandwidth alone is not grounds for rejection: spectral
statistics cannot prove lossless mastering history. Retain original publisher
files and acquisition evidence, and exclude known lossy transcodes separately.

Before cleanup, stop the exact superseded process, check open files and references,
record the deletion inventory, and verify retained paths afterward. Do not remove
raw audio, checkpoints or mixed `target/` trees just because they are ignored.

For a fresh run with the matching prepared VCTK speech supplement:

```bash
cd training
PATH="$PWD/.tools/bin:$PATH" python scripts/run_native_training.py \
  --catalog ../data/catalogs/training-music.jsonl \
  --run-dir ../data/runs/native-300-YYYYMMDD-HHMMSS \
  --processed-root ../data/processed \
  --config configs/diverse_lossless.yaml --minimum-tracks 300 \
  --curation-policy configs/curation_300.yaml \
  --evidence-root ../data/catalogs
```

Slakh is disabled in the current profile; existing directories do not enable it.
Use a profile with the exact recipe of the enabled supplements. The runner
verifies their immutable manifests, freezes committed code and the final music
catalog, prepares music pairs, derives speech's sampling probability from the
smallest retained music genre, then starts training from random initialization.
The run's `progress.json` and stage logs distinguish preparation from training.

During acquisition, `scripts/wait_for_native_training.py` can watch growing
`acquired.jsonl` receipts alongside an audited base catalog. It requires the exact
source commit, verifies prepared supplements before waiting and starts the above
pipeline only once the distinct music count reaches the configured minimum. A
finished or stopped collection below target fails visibly; it never reduces the
target or silently starts with fewer songs. Keep the queue's source/config snapshot
and its `progress.json` under `data/runs/<job-id>/`.

For the requested China/Japan/Korea/Europe/North America run, use the optional
[regional curation profile](dataset-curation.md). The first run uses a 300-work
minimum and basic regional/creator balance;
fine-grained genre and regional-vocal gaps remain advisory. Source review and
quality selection are required before starting. The count-only queue
has been superseded. The selected catalog now meets its 300-work target and
required checks; fine-grained coverage gaps remain acquisition work.

## Source cleanup (2026-10-14)

Removed the retired Slakh/MedleyDB importers, legacy dataset downloader, mix-only
pruner, their obsolete storage guide and importer-only tests. Git history at
`723c028` retains the old files. Current folder/catalog ingestion, mono/stereo
handling, recipe compatibility, licensing records and all runtime models remain.
Docker now accepts prepared libraries, copies the current training dependencies,
and rejects removed acquisition options explicitly.

The root READMEs show current status and usage. Earlier results are indexed in
`docs/research.md`; continuation instructions live in `training/EXPERIMENTS.md`.
Historical model/loss and study modules remain because they are shared by current
experiments or supply reproducible controls. Acquisition queue helpers also still
serve source auditing and retries. Historical dataset identifiers in checkpoint
and recipe readers remain for compatibility; they do not acquire old corpora.

Local deletion receipts are under `data/reports/workspace-cleanup-20261014/`.
P19 uses its frozen source from `b2b8a2d`, its existing Python environment and
registered parent inputs. Resume it using that pipeline/source, not edited main.
Audio, source-rights evidence, frozen runs/checkpoints and mixed Rust build trees
were preserved. Only regenerable caches outside frozen runs are eligible here.

Cleanup validation: 468 local Python tests passed (including six container shell
cases), Ruff lint/format, shell syntax and changed-document links passed. A staged
copy matching Docker's COPY instructions imported train/export/evaluation modules
successfully; a full CUDA container build/run was not performed. Removed nine
regenerable cache directories (2,865,011 bytes); active pipeline and child PIDs
remained 5235 / 5994, and the wide training arm started after cleanup.

## Feature-cache cleanup (2026-10-19)

After P26 and the P27 audit completed, removed **146,013 regenerable NPZ feature
cache files**, 143.76 GiB of logical data / 144.26 GiB of allocated blocks. Observed
volume free space increased by about 144.24 GiB during deletion; other processes
can also affect the volume counter.

| Cache | Files | Logical bytes removed |
|---|---:|---:|
| `factor-p6-20261012/study/cache` | 86,902 | 91,870,013,536 |
| `causal-p2-20261012/cache` | 32,857 | 34,735,368,976 |
| `causal-p3-20261012/study/cache` | 9,434 | 9,973,322,912 |
| `causal-p4-20261012/study/cache` | 8,410 | 8,890,782,880 |
| `envelope-p5-20261012/study/cache` | 8,410 | 8,890,782,880 |

Paths above are relative to `data/runs/`. This cleanup explicitly includes these
derived caches inside historical run directories; it does not remove their
immutable source, configuration, reports or checkpoints. A scan of 1,030
registration/configuration/completion documents found no individual NPZ filename
references. The old cache directory paths remain valid and empty; loaders can
reconstruct their contents from retained PCM, crop specifications and Rust detectors.

Deletion inventory, pre-delete inode/size/mtime checks, completion record and
post-cleanup retention checks are under `data/maintenance/cache-cleanup-20261019/`.
Raw audio, prepared pairs, rights evidence, manifests, every P26 checkpoint and
ONNX export, frozen sources and review receipts remain local. No raw data or
experimental weights are committed. Shared historical model/loss modules remain
because current imports and reproducible controls use them; deleting them would
break those workflows. The READMEs now point to current decisions rather than
repeating a growing list of retired experiments.

Post-cleanup verification passed: all **82 P26 completion receipts and 2,555
referenced file hashes**, registered inputs and frozen sources remain intact.
Rebuilding a five-pair diagnostic batch with an empty disk cache reproduced the
entire prior inspection JSON exactly and left the read-only cache empty.
Local validation: **548 Python tests passed**, Ruff lint/format and changed-document
links passed. No new listening, physical-device or model-quality qualification is claimed.

## 2026-10-23: cache cleanup and English documentation

Removed **20,680 regenerable cache/build files**: 4,002,113,941 logical bytes
(**3.73 GiB**) and 4,045,869,056 allocated bytes (**3.77 GiB**). The inventory covers
Rust `target/debug/incremental`, Python tool caches and 2,194 derived `.npz` feature
cache files in historical study directories. No original audio, prepared pairs,
licenses/manifests, checkpoints, frozen sources/binaries, ONNX exports or failed
validation reports were deleted. Older shared model/loss code remains because it
still supplies current imports and reproducible controls.

Before deletion, the inventory recorded paths, sizes, allocated blocks, inodes and
mtimes; registration documents were checked for individual NPZ references, and open
files/active Cargo work were checked. All **158 retained registration/endpoint
records** kept identical hashes. After cleanup, **211 P38 input/checkpoint/frozen-source
hashes** passed. Rebuilding the same **32 registered training draws** from retained
material reproduced every original gradient norm/cosine and decomposition error
exactly in the extended P39 audit. These checks establish retention and regeneration,
not new model-quality or device qualification.

Local receipts: `data/maintenance/cleanup-20261023/inventory.json`, `receipt.json`
and `post-check.json`. Logical/allocated totals describe deleted files, not a promise
that a shared volume's free-space counter changes by exactly that amount.

Maintained documentation is English, including root instructions, `.agents`, legal
notes and historical study reports. Exact upstream Japanese attribution/work titles
are preserved as provenance. The former Chinese README is an English compatibility
link. Early `.agents` sketches were consolidated against current implementation and
acceptance requirements; obsolete latency, dependency and ignore-file examples are
not current instructions. Historical source text remains in Git history and the
local maintenance snapshot; frozen experiment source is never rewritten for translation.

The [failure registry](failed-experiments.md) indexes unsuccessful/unqualified routes
and conditions for revisiting them. `training/scripts/check_documentation.py` checks
English prose, local links/anchors and P-series indexing in CI. The new P39 diagnostics
retain all timing failures and do not promote weights.

Final documentation checks cover **116 Markdown files**. The historical translation
review retained original numeric table cells, code literals, links and source
provenance, with separately recorded equivalent Chinese number-unit conversions.
These checks do not turn historical metrics into current acceptance or legal review.
Focused objective/gradient tests passed (**44 tests**), and the three new diagnostic/
documentation scripts pass Ruff lint and formatting. The new scripts were also
exercised on actual frozen-model audits and the completed interleaved timing run.

Temporary translation-only model downloads, the isolated translation environment,
caches and rejected drafts created during this task were removed after their
processes exited and an open-file check passed: 18,442 files, 3,310,436,716 logical
bytes (3.08 GiB). This is **not** additional pre-existing project clutter reclaimed
and is separate from the 3.73 GiB inventory above. Original documentation snapshots,
reviewed translations, verification scripts and receipts remain under
`data/maintenance/english-docs-20261023/`; `temporary-cleanup.json` records deletion,
and `final-review.json` binds the applied historical reports. No translation model
is used to initialize SoundEx or included in its weights.

## 2026-11-11: maintenance during P74 training

Removed **1,891 confirmed regenerable files**, totaling **282,906,381 logical
bytes (269.80 MiB)** and **286,846,976 allocated bytes (273.56 MiB)**.

| Removed material | Files | Logical bytes |
| --- | ---: | ---: |
| Rust `target/debug/incremental` contents | 1,450 | 214,362,835 |
| Current training-tree Python bytecode | 367 | 5,000,143 |
| Current training-tree pytest/Ruff caches | 14 | 113,323 |
| Old P4/P5/P6 smoke feature caches | 60 | 63,430,080 |

The NPZ files came only from `p4-smoke-20261012/cache`,
`envelope-p5-smoke-20261012/cache` and `factor-p6-smoke-20261012/cache`, relative
to `data/runs/`. All sixty were reconstructed without disk-cache writes from
retained crop specifications, hash-verified paired PCM/manifests and their exact
detector binaries. Every generated tensor was bit-identical to the cached tensor
before deletion; no numerical tolerance was introduced for cleanup.

The inventory recorded each file's size, allocated blocks, inode, modification
time and SHA-256. A reference scan covered 6,269 registration/configuration/source/
completion records and found no individual candidate references. Active P74
bindings were checked separately. Immediately before removal, all candidate
metadata/hashes still matched and the open-file check found no candidate in use.
Named cache roots remain available for regeneration.

An initial broad process guard stopped before deleting anything because tools
were building an unrelated checkout. The retained follow-up checks establish
working-directory ownership and absence of SoundEx references; the scoped guard
then passes with no active SoundEx build or candidate open handle. No process
was stopped. Both versions of the audit and the initial stopped attempt remain
in the local maintenance directory.

The active P74 run, its frozen source, cache, checkpoints, detector and evaluation
dependencies were excluded. Frozen sources/binaries and bytecode inside historical
runs, original audio, prepared pairs, rights evidence, all model weights/exports
and failed-validation records remain intact. Historical source modules were not
classified as garbage merely because a newer experiment exists: current imports
and reproducible comparisons still use them. The virtual environment and remaining
mixed Cargo build tree were retained.

Local evidence is under `data/maintenance/cleanup-20261111/`: `inventory.json`,
`regeneration.json`, `initial-delete-guard.json`, `pre-delete.json`, `deletion.json`
and `post-check.json`. `training-status.json` records the separately verified P74
endpoint/current-checkpoint state. Post-cleanup verification passed for all
**6,269 retained record hashes and 95,649 registered P74 input hashes**; all
deleted paths are absent. The training process continued to 12,352 updates in
its second trajectory, with no failure file. Documentation checks pass for all
155 maintained Markdown files. No training, model-selection or runtime policy
was changed by maintenance.

The shared volume's observed free-space increase during deletion was 229,449,728
bytes. Concurrent activity can affect this counter; it is not interchangeable
with logical or allocated bytes removed. `receipt.json` binds the local audit
sources and completed maintenance evidence. No training data is included in Git.
