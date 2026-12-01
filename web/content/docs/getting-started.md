---
title: Getting Started
description: Start the local Rust workbench server, SvelteKit development UI, and offline Rust CLI.
order: 2
---

# Getting Started

## Running the Local Workbench

Start both `soundex-server` (`127.0.0.1:4780`) and the Vite dev server (`127.0.0.1:5173`, proxying `/api` HTTP + WebSocket requests to the Rust backend):

```bash
make dev
```

Or run the unified launcher script directly:

```bash
./scripts/dev-workbench.sh
```

Individual targets are also available:

- `make server` — Launch `cargo run --release -p soundex-server`
- `make web` — Launch `pnpm --dir web dev`
- `make test` — Run Rust workspace tests and targeted Python suites

## Command-Line Enhancement

Enhance any supported audio file (`WAV`, `FLAC`, `MP3`, `AAC/M4A`, `OGG`) using `soundex-cli` and `soundex-io`:

```bash
cargo run --release -p soundex-cli -- input.mp3 -o enhanced.wav --enhancement-mode envelope --model data/preserved/p123-envelope-holes-stereo/p123-full-chain-s1.sxenv --bits 24
```

To inspect detected bandwidth without generating output, add `--dry-run`.

## Preserved Presets

The server exposes four presets through `GET /api/presets`:

- `p123-full`: Bounded envelope + hole fill + P121 learned stereo (`455,106` parameters).
- `p122-holes`: Bounded envelope + retained-band hole fill (`219,297` parameters).
- `p119-envelope`: Confirmed bounded-context P115-A envelope (`219,297` parameters).
- `spectral-dsp`: Model-free heuristic spectral extension fallback (always available without `.sxenv` weights).
