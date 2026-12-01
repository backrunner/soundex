"""Export a P108/P109 EnvelopePredictor (+ optional P121 StereoPredictor) to `.sxenv`.

Layout (read by crates/soundex-core/src/envelope.rs): b"SXENV001", u32 LE header
length, JSON header, then f32 LE tensors in PyTorch order. Experimental opt-in
artifact; the production ONNX contract is unchanged.
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch

from models.envelope_predictor import FFT_SIZE, HOP, EnvelopePredictor

MAGIC = b"SXENV001"


def tensors(model):
    sd = model.state_dict()
    names = ["inp.0.weight", "inp.0.bias"]
    for layer in range(model.layers):
        names += [f"gru.{k}_l{layer}" for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]
    names += ["out.weight", "out.bias"]
    return [(n, sd[n].detach().to(torch.float32).cpu().numpy()) for n in names]


def write(
    model,
    target,
    path,
    *,
    warmup_frames=32,
    provenance=None,
    fill_gate_db=None,
    context_period_frames=None,
    hole_fill=None,
    stereo_model=None,
    stereo_fill=None,
):
    """Write `model` (and optional `stereo_model`) to `path`; returns the header dict.

    `context_period_frames` (P116) declares bounded GRU context: two staggered
    instances restarted every `period` hops (see `evaluation.envelope_fill`).
    `hole_fill` (P122) is a dict {"gate_db": [low, high], "hole_db": x, "seed": n}
    enabling retained-band hole filling (see `evaluation.hole_fill`).
    `stereo_model` + `stereo_fill` (P121) appends the causal mid/side GRU weights
    and declares {"warmup_frames", "context_period_frames", "gate_db"}.
    """
    if target not in ("deficit", "level"):
        raise ValueError("target must be deficit or level")
    if model.arm != "band":
        raise ValueError("only the half-ERB band arm has a native fill")
    parts = tensors(model)
    stereo_header = None
    if stereo_model is not None or stereo_fill is not None:
        if stereo_model is None or stereo_fill is None:
            raise ValueError("stereo_model and stereo_fill must be provided together")
        stereo_warmup = int(stereo_fill.get("warmup_frames", 32))
        stereo_gate = [float(v) for v in stereo_fill.get("gate_db", (0.0, 6.0))]
        stereo_header = {
            "input": int(stereo_model.inp[0].in_features),
            "hidden": int(stereo_model.hidden),
            "layers": int(stereo_model.layers),
            "output": int(stereo_model.out.out_features),
            "warmup_frames": stereo_warmup,
            "gate_db": stereo_gate,
        }
        if stereo_fill.get("context_period_frames") is not None:
            s_period = int(stereo_fill["context_period_frames"])
            if s_period % 2 or s_period // 2 <= stereo_warmup:
                raise ValueError("stereo context period must be even and above twice the warmup")
            stereo_header["context_period_frames"] = s_period
        stereo_parts = [(f"stereo.{n}", t) for n, t in tensors(stereo_model)]
        parts.extend(stereo_parts)

    payload = b"".join(np.ascontiguousarray(t, "<f4").tobytes() for _, t in parts)
    header = {
        "format": "soundex-envelope",
        "version": 1,
        "experimental": True,
        "input": int(model.inp[0].in_features),
        "hidden": int(model.hidden),
        "layers": int(model.layers),
        "output": int(model.out.out_features),
        "activation": "gelu-erf",
        "band_layout": "half-erb-4k-24k",
        "target": target,
        "warmup_frames": int(warmup_frames),
        "fft_size": FFT_SIZE,
        "hop_size": HOP,
        "tensors": [{"name": n, "shape": list(t.shape)} for n, t in parts],
        "parameters": int(sum(t.size for _, t in parts)),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "provenance": provenance or {},
    }
    if fill_gate_db is not None:  # Absent key = no gate, as in P110 artifacts.
        header["fill_gate_db"] = [float(v) for v in fill_gate_db]
    if context_period_frames is not None:  # Absent key = one unbounded stream (P110-P113).
        period = int(context_period_frames)
        if period % 2 or period // 2 <= int(warmup_frames):
            raise ValueError("context period must be even and above twice the warmup")
        header["context_period_frames"] = period
    if hole_fill is not None:  # Absent key = no hole filling (P110-P119 artifacts).
        header["hole_fill"] = {
            "gate_db": [float(v) for v in hole_fill["gate_db"]],
            "hole_db": float(hole_fill["hole_db"]),
            "seed": int(hole_fill["seed"]),
        }
    if stereo_header is not None:
        header["stereo_fill"] = stereo_header
    blob = json.dumps(header, sort_keys=True).encode()
    Path(path).write_bytes(MAGIC + struct.pack("<I", len(blob)) + blob + payload)
    return header


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", choices=("deficit", "level"), required=True)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    model = EnvelopePredictor("band", config["hidden"], config["layers"])
    model.load_state_dict(state["model"])
    header = write(
        model.eval(),
        args.target,
        args.output,
        warmup_frames=config["warmup_frames"],
        provenance={
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "checkpoint": str(args.checkpoint),
        },
    )
    print(json.dumps({k: header[k] for k in ("parameters", "payload_sha256", "target")}))


if __name__ == "__main__":
    main()
