# SoundEx

[CI](https://github.com/backrunner/soundex/actions/workflows/ci.yml) · [Apache-2.0](LICENSE)

SoundEx is a Rust library, CLI, audio workbench, and PyTorch research pipeline for restoring lossy compressed audio. It reconstructs missing or damaged high-frequency spectral shape, energy envelopes, retained-band holes, and treble stereo width while protecting preserved low bands, transients, and lossless inputs.

**Status:** the Rust runtime, CLI, training/export pipeline, and experimental `.sxenv` envelope/hole-fill/stereo artifacts are implemented locally. Qualified official release weights are not yet published; bundled ONNX fixtures exercise the runtime contract without improving audio quality. See [model status](models/README.md).

## Architecture

| Component | Path | Role |
| --- | --- | --- |
| `soundex-dsp` | `crates/soundex-dsp` | Causal STFT/WOLA (FFT 256 / hop 128), bandwidth gate, crossover, phase smoothing, limiter, envelope/hole fill, and stereo decorrelation |
| `soundex-core` | `crates/soundex-core` | Streaming & offline `SoundExProcessor`, lock-free `RealtimeProcessor` worker (`256`-frame fixed delay), `.sxenv` and ONNX inference |
| `soundex-io` | `crates/soundex-io` | Multi-format decoding (`MP3`, `AAC/M4A`, `FLAC`, `WAV`, `OGG`), `rubato` `44.1/48 kHz` resampling, stereo downmix, and WAV encoding |
| `soundex-cli` | `crates/soundex-cli` | Audio file decode/enhance/encode CLI (`MP3`, `AAC/M4A`, `FLAC`, `WAV`, `OGG`) |
| `soundex-server` | `crates/soundex-server` | Local HTTP + WebSocket API for Audio Lab streaming, batch enhancement, and strictly blinded ABX packs |
| `web` | `web/` | Engineered `svedocs` documentation site, real-time Stream/Batch Audio Lab (`/workbench`), and Blind ABX Studio (`/abx`) |
| `training` | `training/` | PyTorch training, export (`export_onnx.py`, `export_envelope.py`), and evaluation suite ([scripts index](training/scripts/INDEX.md)) |
| `docs` | `docs/` | Engineering standards, registries, and archived [study reports](docs/studies/README.md) |

## Model & DSP Tracks

- **Production contract (`EnhancementMode::Neural`, ONNX):** FP32 `[batch, 2, 1, 129]` (or 1.4 [causal context](docs/studies/causal-context-20261011.md) 9-frame) artifact with `<= 2M` parameters and `< 8 MiB` weight ceiling, validated against [parity budgets](docs/parity.md).
- **Confirmed experimental envelope (`EnhancementMode::Envelope`, `.sxenv`):**
  - **[P119](docs/studies/confirmation-p119.md)** confirmed the bounded-context causal GRU (`P115` arm A, `context_period_frames = 256`, `[0, 6] dB` soft fill gate) on 32 never-scored works against the native P74 parent (`-2.38 / -2.21 dB` ERB RMS, `-0.06 / -0.29 dB` clean preserved LSD).
  - **[P120–P122](docs/studies/stereo-holes-p120-p122.md)** added retained-band hole filling (`P122`, ported natively in Rust) and a causal learned mid/side treble width predictor (`P121`), with a 27-trial blinded A/B/X study (`P123`) awaiting listener ratings and fresh-panel confirmation.

See [research status](docs/research.md), [restoration research milestone](docs/restoration-research-milestone.md), and the [failed/unqualified experiment registry](docs/failed-experiments.md) for complete experiment records and counterexamples.

## Quick start

Requires **Rust 1.88+** and a C/C++ build toolchain. The default `ort-backend` build downloads ONNX Runtime binaries on first build.

```bash
git clone https://github.com/backrunner/soundex.git
cd soundex
cargo run --locked -p soundex-core --example offline_demo
cargo run --locked -p soundex-core --example realtime_demo
```

### File CLI

Analyze without modifying audio:

```bash
cargo run --locked -p soundex-cli -- target/demo/input.wav --dry-run
```

Process an audio file with the bundled test fixture or a local `.sxenv` / `.onnx` model:

```bash
cargo run --locked -p soundex-cli -- target/demo/input.wav \
  --model tests/fixtures/low-latency-identity.onnx \
  --output target/demo/cli-output.wav --bits 24
```

Supports `MP3`, `AAC`, `M4A`, `FLAC`, `WAV`, and `OGG Vorbis` input and `16`/`24`-bit PCM or `32`-bit float WAV output.

### Workbench, Docs & Blind ABX Studio

Launch the local Rust backend (`127.0.0.1:4780`) alongside the `svedocs` documentation and SvelteKit Audio Lab (`http://127.0.0.1:5173`):

```bash
make dev
# or: ./scripts/dev-workbench.sh
```

- **Docs Site (`/docs`)**: Architecture, real-time contract, evaluation protocol, and P107–P123 research summaries.
- **Audio Lab (`/workbench`)**: Import WAV/FLAC/MP3/M4A/OGG or diagnostic clips; inspect **Real-Time Stream Mode** (`RealtimeProcessor` WebSocket audio, live Before/After spectrum + waterfall, per-hop worker compute latency chart) or **One-Shot Batch Mode** (LTAS, spectrograms, Wet/Dry/Delta audition, 16/24/32f WAV export).
- **Blind ABX Studio (`/abx`)**: Conduct the 27-trial `soundex-p123-abx-v1` listening test with 8 ms equal-power crossfades, persistent draft storage, JSON export, and server-side binomial unblinding only upon full completion.

## Real-time integration

Create `RealtimeProcessor` on a control thread before starting audio and call `process` on `128`-frame hop boundaries from the audio callback:

```rust,no_run
use soundex_core::{RealtimeProcessor, SoundExConfig};

let mut stream = RealtimeProcessor::new(
    SoundExConfig::with_model("/path/to/model.onnx")
        .sample_rate(48_000)
        .channels(2),
)?;
let input = [0.0_f32; 128 * 2];
let mut output = [0.0_f32; 128 * 2];
stream.process(&input, &mut output)?;
let health = stream.stats();
stream.shutdown();
# Ok::<(), soundex_core::SoundExError>(())
```

| Parameter | Standard |
| --- | --- |
| Sample rate / framing | Native `44.1` or `48 kHz`, `FFT 256 / hop 128`, mono or stereo |
| Fixed adapter delay | `256` frames (`5.80 ms` @ `44.1 kHz`, `5.33 ms` @ `48 kHz`) |
| Software latency target / redline | `< 8 ms` target, `< 10 ms` redline (including callback & integration buffers) |
| Callback execution budget | `p99 < 100 us`, `max < 500 us` (zero allocation, locking, or inference) |
| Worker availability | `<= 0.1%` miss ratio, `<= 20 ms` max miss burst |

[Library APIs](docs/library.md) · [Real-time standard](docs/realtime-standard.md) · [Evaluation protocol v2](docs/evaluation-protocol.md) · [Performance benchmarks](docs/performance.md)

## Development

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo check --locked -p soundex-core --no-default-features --all-targets

cd training
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python scripts/check_documentation.py
```

See [training setup](training/README.md), [held-out evaluation](training/evaluation/README.md), and [contributing guide](CONTRIBUTING.md).

## License

Source, documentation, demos, synthetic test graphs, and **official released weights** use **[Apache License 2.0](LICENSE)**.

[Weight license scope](MODEL_WEIGHTS_LICENSE.md) · [Model card template](models/MODEL_CARD.template.md) · [Weight release checklist](legal/MODEL_RELEASE_CHECKLIST.md) · [NOTICE](NOTICE) · [Licensing overview](legal/LICENSING.md) · [Training data policy](legal/TRAINING_DATA.md) · [Dataset survey](docs/datasets.md)

Copyright 2026 BackRunner and SoundEx Contributors.
