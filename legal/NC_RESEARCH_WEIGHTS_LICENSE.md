# SoundEx Non-Commercial Research Model Weights License (`SoundEx-NC-Research-1.0`)

Version 1.0, 2026-12-22.

## 1. Scope and Separation from Software Code

SoundEx software source code, DSP libraries, and training/evaluation scripts remain
licensed under the [Apache License, Version 2.0](../LICENSE).

This license (`SoundEx-NC-Research-1.0`) governs **model weight artifacts,
checkpoints, teacher predictions, and distilled student weights** whose training
or distillation lineage includes non-commercial, share-alike, or academic research
audio corpora (such as MUSDB18-HQ, MAESTRO, CC BY-NC / CC BY-NC-SA / CC BY-SA
recordings, or other non-commercial lossless research datasets).

## 2. Permitted Non-Commercial Uses

Subject to the conditions in Section 3, you are granted a worldwide, royalty-free,
non-exclusive, non-transferable license to:

1. Download, load, and execute the model weights for **personal, academic,
   educational, and non-commercial research** audio restoration and evaluation;
2. Distill, fine-tune, quantize, or adapt the model weights for **non-commercial
   research** purposes;
3. Redistribute the unmodified model weights or non-commercial derivative weights
   at no charge (excluding reasonable medium/hosting costs, with zero commercial
   monetization), provided all derivative weights remain governed by
   `SoundEx-NC-Research-1.0` or compatible non-commercial terms.

## 3. Conditions and Restrictions

1. **Non-Commercial Use Only.** You may not use the governed model weights, their
   outputs, or distilled/fine-tuned derivatives in any commercial product, paid
   service, commercial SaaS/API, monetized application, or revenue-generating
   production workflow without obtaining separate commercial clearance or training
   an independent artifact exclusively on commercially cleared data.
2. **Attribution and Provenance.** Any redistribution of the weights or research
   results must retain this license notice, the accompanying model card, and the
   upstream dataset and artist attributions documented in the artifact's provenance
   manifest.
3. **No Rights in Upstream Audio.** No training audio is distributed with the
   weights, and this license grants no copyright or performance rights in any
   underlying musical composition or sound recording.
4. **Explicit Opt-Out Compliance.** Training and derivative research under this
   policy continue to honor explicit creator AI-training opt-outs and preserve
   strict separation from held-out evaluation recordings.

## 4. Disclaimer of Warranty and Limitation of Liability

THE MODEL WEIGHTS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE, ACCURACY OF SPECTRAL RECONSTRUCTION, OR NON-INFRINGEMENT. IN
NO EVENT SHALL THE AUTHORS OR CONTRIBUTORS BE LIABLE FOR ANY CLAIM, DAMAGES, OR
OTHER LIABILITY ARISING FROM, OUT OF, OR IN CONNECTION WITH THE MODEL WEIGHTS OR
THEIR USE.
