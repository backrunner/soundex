# SoundEx

SoundEx estimates missing high-frequency detail in lossy audio. Its PyTorch
models operate on complex spectra. The streaming models carry explicit state
between frames. The offline models can use both earlier and later frames.

**Release status** — This repository contains model definitions. There are no
released weights yet. Randomly initialized models can verify the interface,
but cannot restore music.

## Model family

| Class | Size | Parameters | Context |
| --- | --- | ---: | --- |
| `streaming` | `live` | 1,950,420 | Causal |
| `streaming` | `wide` | 7,352,740 | Causal |
| `FileTeacher` | `compact` | 7,385,348 | Bidirectional |
| `FileTeacher` | `medium` | 103,445,252 | Bidirectional |
| `FileTeacher` | `large` | 290,983,812 | Bidirectional |
| `FileTeacher` | `xl` | 1,026,539,268 | Bidirectional |
| `FileTeacher` | `xxl` | 2,843,006,724 | Bidirectional |

Parameter counts describe the architectures. They do not establish quality,
device latency or the availability of pretrained weights.

## Check the interface

Install with `python -m pip install .` using Python 3.10 or later. The example
uses a pair of synthetic silent spectra and keeps a separate state per channel.

```python
import torch
import soundex

model = soundex.streaming("live").eval()
features = torch.zeros(2, 2, 1, 129)
features[:, 0] = -200.0
rates = torch.full((2, 1), 48000.0)
state = model.initial_state(2)
with torch.inference_mode():
    output, state = model(features, state, rates)
assert output.shape == features.shape
```

Use a 256-point periodic Hann analysis with a 128-sample hop at 44.1 or
48 kHz. Inputs have shape `[channels, 2, frames, 129]`. Plane 0 holds
magnitude in dB with a floor of −200 dB and plane 1 holds phase in radians.
Streaming outputs use the same layout. Carry state forward only for the same
continuous stream and channel order. Reset it when starting a different file.

For offline inference, call `soundex.predict(model, features, 48000)` with
`model = soundex.FileTeacher("compact").eval()`. The function stitches
overlapping predictions and returns real and imaginary components in planes
0 and 1. Waveform synthesis and playback are separate from these models.

## License

The model code is available under [Apache 2.0](LICENSE). See [NOTICE](NOTICE),
[license scope](legal/LICENSING.md) and [weight licensing](MODEL_WEIGHTS_LICENSE.md).
