# SoundEx (WIP)

> [!IMPORTANT]
> **Work in Progress — Models Currently in Training.**
> This repository publishes SoundEx's PyTorch model architectures, training
> objectives, and resumable teacher/distillation training code. The primary
> `BSRoFormerTeacher` (`large`, `273.3M`) and multi-tier causal streaming
> distillation pipeline are actively **in training**. No pretrained weights have
> been released yet. Randomly initialized models can verify the interfaces and
> training loops, but cannot restore audio until trained checkpoints are published.

SoundEx restores missing or damaged high-frequency spectral detail in lossy
compressed audio. It pairs a high-capacity offline stereo teacher with explicit-state
causal streaming students trained via paired lossless supervision and distillation.

## Model family

Parameter counts are reported in millions (`M`). They describe architecture size
only and do not establish restoration quality, device latency, or weight availability.

### Offline teacher (`BSRoFormerTeacher`, `FFT 1024 / hop 128`)

Dual-resolution 32-subband Axial BS-RoFormer stereo teacher with alternating
bidirectional time/frequency RoPE attention, per-subband SwiGLU experts, and
channel-swap-equivariant stereo interaction.

| Class | Size | Parameters | Context | Status |
| --- | --- | ---: | --- | --- |
| `BSRoFormerTeacher` | `small` | `41.0M` | Bidirectional (stereo) | Architecture ready |
| `BSRoFormerTeacher` | `medium` | `100.3M` | Bidirectional (stereo) | Architecture ready |
| `BSRoFormerTeacher` | `large` | `273.3M` | Bidirectional (stereo) | **In training** (primary teacher) |
| `BSRoFormerTeacher` | `xl` | `438.3M` | Bidirectional (stereo) | Architecture ready |

Training-only adversarial critic: `MultiScaleHighBandDiscriminator` (`1.94M`,
4-resolution phase-aware stereo high-band STFT critic, `0 ms` inference cost).

### Causal streaming students (`streaming`, `FFT 256 / hop 128`)

Explicit-state 16-band causal generators (`CausalBandSplitGenerator`) with
per-channel streaming state (`state_size <= 32,768` floats).

| Function / Alias | Size | Parameters | State floats | Target tier | Status |
| --- | --- | ---: | ---: | --- | --- |
| `streaming("live")` (`tier3_lite_cpu`) | `live` | `1.95M` | 14,087 | Single-core CPU | Planned distillation |
| `streaming("wide")` | `wide` | `7.35M` | 21,767 | Causal control | Architecture ready |
| `streaming("pro")` (`tier2_pro_cpu`) | `pro` | `11.0M` | 24,227 | Multi-core CPU / iGPU | Planned distillation |
| `streaming("ultra")` (`tier1_ultra_gpu`) | `ultra` | `39.7M` | 30,707 | Desktop GPU / Apple Silicon | Planned distillation |

### Legacy offline architecture (`FileTeacher`, `FFT 256 / hop 128`)

Kept for interface compatibility with earlier spectral-tile experiments.

| Class | Size | Parameters | Context |
| --- | --- | ---: | --- |
| `FileTeacher` | `compact` | `7.39M` | Bidirectional |
| `FileTeacher` | `medium` | `103.4M` | Bidirectional |
| `FileTeacher` | `large` | `291.0M` | Bidirectional |
| `FileTeacher` | `xl` | `1,026.5M` | Bidirectional |
| `FileTeacher` | `xxl` | `2,843.0M` | Bidirectional |

## Installation

Requires Python 3.10+ and PyTorch 2.3+.

```bash
# Model architectures and losses only
python -m pip install .

# Include training and distillation dependencies (adds numpy)
python -m pip install ".[train]"
```

## Check the model interfaces

### Offline teacher (`BSRoFormerTeacher`)

`BSRoFormerTeacher` takes stereo PCM `[batch, 2, samples]` and sample rates
`[batch]` (`44100` or `48000` Hz), returning `(raw_wave, fused_wave, gate, latents)`.

```python
import torch
import soundex

teacher = soundex.BSRoFormerTeacher("small", use_checkpoint=False).eval()
stereo = torch.zeros(1, 2, 4096)
rates = torch.tensor([48000])
with torch.inference_mode():
    raw_wave, fused_wave, gate, _ = teacher(stereo, rates)
assert fused_wave.shape == stereo.shape
```

### Causal streaming (`streaming`)

Use a 256-point periodic Hann analysis with a 128-sample hop at 44.1 or 48 kHz.
Inputs have shape `[channels, 2, frames, 129]`, with magnitude in dB (floor
`-200 dB`) in plane 0 and phase in radians in plane 1. Keep state per physical
channel along a continuous stream and reset it for a new recording.

```python
import torch
import soundex

model = soundex.streaming("live").eval()  # or "wide", "pro", "ultra"
features = torch.zeros(2, 2, 1, 129)
features[:, 0] = -200.0
rates = torch.full((2, 1), 48000.0)
state = model.initial_state(2)
with torch.inference_mode():
    output, state = model(features, state, rates)
assert output.shape == features.shape
```

For legacy offline tile inference, call `soundex.predict(model, features, 48000)`
with `model = soundex.FileTeacher("compact").eval()`. Waveform synthesis and
playback are separate from the streaming spectral interface.

## Training and distillation (WIP)

`soundex.train` provides the resumable training and distillation CLI used to train
the teacher and distill causal streaming students across CUDA (BF16 / FP16 with
`GradScaler`), XLA / TPU (BF16 via `torch_xla`), MPS, and CPU.

Prepare a JSON Lines manifest (`pairs.jsonl`) where each line points to an aligned
zero-lag stereo `.npz` pair containing `clean` and `degraded` float32 arrays of
shape `[2, N]`:

```json
{"pair_file": "/path/to/pair_0001.npz", "sample_rate": 48000, "genre": "rock", "corpus": "music"}
```

### Stage 1: Train `BSRoFormerTeacher`

```bash
python -m soundex.train teacher \
  --pairs pairs.jsonl \
  --output-dir runs/teacher \
  --size large \
  --steps 16384 \
  --batch-size 4 \
  --grad-accum 2 \
  --disc-start 1536
```

### Stage 2: Distill into causal streaming students

```bash
python -m soundex.train distill \
  --pairs pairs.jsonl \
  --teacher-ckpt runs/teacher/teacher_large/teacher_final.pt \
  --output-dir runs/student \
  --size live \
  --teacher-weight 0.45 \
  --steps 16384
```

Use `--size ultra`, `pro`, or `live` for target tiers, or pass a trained student
checkpoint as `--teacher-ckpt` for progressive distillation (`large -> ultra -> pro -> live`).
Set `--teacher-weight 0.0` for a matched direct-supervision control.

## License

The model definitions, losses, and training code are licensed under
[Apache 2.0](LICENSE). See [NOTICE](NOTICE), [license scope](legal/LICENSING.md),
[weight licensing](MODEL_WEIGHTS_LICENSE.md), and the
[non-commercial research weight license](legal/NC_RESEARCH_WEIGHTS_LICENSE.md).
