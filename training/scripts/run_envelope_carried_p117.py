"""P117: carried GRU state across consecutive windows versus a matched restart control.

P116 showed that the P113 envelope GRU, trained on independent 256-frame
segments, drifts when deployed as one unbounded stream, and that bounding its
state age to 256 hops removes the drift. P117 asks whether training *with*
carried state (truncated backpropagation through time over long contiguous
crops) yields a model that is stable as an unbounded stream and uses more than
0.68 s of history.

Both arms see identical data: the same 30-s contiguous sequences (P115 work
pool, splits and genre-tempered weights), the same 256-frame windows advancing
by 224 frames, the same identity flags and gains, and the same supervised
frames (the last 224 of each window). They differ only in the initial GRU state
of each window:

* ``restart``: a zero state, the first 32 frames being warmup (P113 practice);
* ``carried``: the state saved after the first 224 frames of the previous
  window of the same sequence (detached), i.e. the true stream state at the
  window start. A sequence's first window starts from zero in both arms.

The first 32 frames of every window are recomputed from the carried state and
never supervised, so supervision is frame-for-frame identical. Final endpoints
only. SPDX-License-Identifier: Apache-2.0
"""

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.audio_prep import align_codec_pair, encode_decode_ffmpeg  # noqa: E402
from data.protocol import load_recipe_from_profile  # noqa: E402
from evaluation import envelope_fill as ef  # noqa: E402
from export_envelope import write  # noqa: E402
from models.envelope_predictor import (  # noqa: E402
    ACTIVE,
    BANDS,
    LOG_FLOOR,
    EnvelopePredictor,
    band_matrix,
    envelope_loss,
    features,
    parameter_count,
    stft_power,
)
from scripts import run_envelope_diverse_p115 as p115  # noqa: E402
from scripts import run_envelope_p108 as p108  # noqa: E402
from scripts import run_envelope_p109 as p109  # noqa: E402

REPO = p108.REPO
P115_RUN = REPO / "data/runs/envelope-diverse-p115-20261129"
CONFIG = {
    **{
        k: p115.CONFIG[k]
        for k in (
            "warmup_frames",
            "batch",
            "lr",
            "lr_final",
            "weight_decay",
            "grad_clip",
            "gain_augment_db",
            "diff_weight",
            "steps",
            "identity_share",
            "gate_db",
            "layers",
        )
    },
    "seed": 117,
    "hidden": 128,
    "window": 256,  # = P113/P115 segment_frames.
    "advance": 224,  # window - warmup: consecutive windows share 32 frames.
    "sequence_seconds": 30.0,
    "sequences_per_train_work": 10,
    "sequences_per_validation_work": 2,
    "arms": ["carried", "restart"],
    "train_seeds": [1, 2],
    "context": [256, 32],
}
RULES = (
    "Prospective; registered before data generation and training. Same P115 works, splits "
    "and weights; both arms see identical windows, flags, gains and supervised frames and differ "
    "only in each window's initial GRU state (carried stream state versus zero). Evaluation "
    "(shared with P115): native soundex-stream-eval, SmoothKnee, gate [0, 6] dB, 64-s excerpts "
    "of the fresh P115 (24) and P114 (16) panels, pooled unless stated. Matched deployments: "
    "carried arm streaming (unbounded state), restart arm bounded context 256/32. "
    "(1) Learning: both arms' final validation level error below step 0. (2) History use "
    "(primary): in both seeds, carried-streaming ERB RMS below restart-bounded ERB RMS of the "
    "same seed, interval below zero, and clean preserved LSD not an 'increase'. (3) Stream "
    "stability: in both seeds, carried-streaming ERB RMS in the last 16-s part minus the first "
    "16-s part is not an 'increase'; restart-streaming is reported as the drift control. "
    "(4) Candidate: carried streaming below the native P74 parent on each panel (interval below "
    "zero) with clean preserved LSD versus P74 not an 'increase', both seeds. (5) Reported: "
    "carried streaming minus carried bounded (same weights; history beyond 256 hops), "
    "restart-streaming, P115 arm A and P113 (bounded), per panel/codec/genre/16-s part, "
    "validation by stream position. No promotion; listening not covered."
)


def windows_in(frames):
    """Number of complete 256-frame windows advancing by 224 frames."""
    w, a = CONFIG["window"], CONFIG["advance"]
    return 0 if frames < w else (frames - w) // a + 1


def register(out):
    reg115 = json.loads((P115_RUN / "registration.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    code = [
        Path(__file__).resolve(),
        ROOT / "scripts/run_envelope_diverse_p115.py",
        ROOT / "scripts/run_envelope_p109.py",
        ROOT / "models/envelope_predictor.py",
        ROOT / "evaluation/envelope_fill.py",
    ]
    registration = {
        "study": "p117-envelope-carried",
        "registered": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": CONFIG,
        "rules": RULES,
        "works": reg115["works"],
        "pool_from": str(P115_RUN / "registration.json"),
        "pool_sha256": p108.sha(P115_RUN / "registration.json"),
        "profile": str(p115.PROFILE),
        "profile_sha256": p108.sha(p115.PROFILE),
        "ffmpeg": p115.FFMPEG,
        "ffmpeg_sha256": p108.sha(p115.FFMPEG),
        "panel_catalogs": reg115["panel_catalogs"],
        "code_sha256": {str(p.relative_to(REPO)): p108.sha(p) for p in code},
    }
    (out / "registration.json").write_text(json.dumps(registration, indent=1))
    train = [w for w in reg115["works"] if w["split"] == "train"]
    print(json.dumps({"works": len(reg115["works"]), "train": len(train)}))


def _sequences(task):
    """Contiguous codec sequences of one original; one codec and channel view each."""
    work, count, index, seed = task
    os.environ["PATH"] = str(Path(p115.FFMPEG).parent) + os.pathsep + os.environ["PATH"]
    recipe = load_recipe_from_profile(p115.PROFILE)
    codecs = [c for c in recipe.codecs if not c.held_out]
    roles = dict(recipe.channel_roles)
    rng = np.random.default_rng([seed, int(work["audio_sha256"][:12], 16)])
    info = sf.info(work["path"])
    sr, total = info.samplerate, info.frames
    stereo = info.channels >= 2
    length = min(int((CONFIG["sequence_seconds"] + 0.5) * sr), total)
    out, prov = [], []
    for k in range(count):
        start = int((k + rng.uniform(0.1, 0.9)) / count * max(total - length, 0))
        audio, _ = sf.read(
            work["path"], start=start, frames=length, dtype="float32", always_2d=True
        )
        audio = audio[:, :2] if stereo else audio[:, :1]
        rate = (44100, 48000)[(index + k) % 2]
        codec = codecs[(index * 5 + k) % len(codecs)]
        g = math.gcd(sr, rate)
        clean = np.ascontiguousarray(resample_poly(audio, rate // g, sr // g, axis=0), np.float32)
        try:
            pair = align_codec_pair(clean, encode_decode_ffmpeg(clean, rate, codec), rate, recipe)
        except Exception as error:  # Retained as provenance, never silently dropped.
            prov.append({"sequence": k, "codec": codec.id, "error": str(error)})
            continue
        if stereo:
            names = ["left", "right", "mid", "side"]
            p = np.array([roles[n] for n in names])
            role = names[int(rng.choice(4, p=p / p.sum()))]
            pick = {
                "left": lambda x: x[:, 0],
                "right": lambda x: x[:, 1],
                "mid": lambda x: x.mean(1),
                "side": lambda x: (x[:, 0] - x[:, 1]) / 2,
            }[role]
        else:
            role, pick = "mono", (lambda x: x[:, 0])
        cl, dg = pick(pair.clean).astype(np.float64), pick(pair.degraded).astype(np.float64)
        pd, pr = stft_power(dg)[0], stft_power(cl)[0]
        xd, rd = features(pd, rate)
        xc, rc = features(pr, rate)
        m = band_matrix(rate)
        er, ed = pr @ m, pd @ m
        level = np.log10(er + LOG_FLOOR)
        deficit = np.log10(np.maximum(er - ed, p109.DEFICIT_FLOOR_REL * er) + LOG_FLOOR)
        if windows_in(len(xd)) < 2:
            prov.append({"sequence": k, "codec": codec.id, "error": "shorter than two windows"})
            continue
        out.append(
            (
                xd[:, :129].astype(np.float16),
                np.stack([rd, xd[:, 130]], -1).astype(np.float32),
                xc[:, :129].astype(np.float16),
                np.stack([rc, xc[:, 130]], -1).astype(np.float32),
                level.astype(np.float16),
                deficit.astype(np.float16),
            )
        )
        prov.append(
            {
                "sequence": k,
                "source_start": start,
                "rate": rate,
                "codec": codec.id,
                "role": role,
                "frames": len(xd),
                "offset": int(pair.offset_samples),
            }
        )
    return work["audio_sha256"], out, prov


SHAPES = {
    "xd": (129, np.float16),
    "rd": (2, np.float32),
    "xc": (129, np.float16),
    "rc": (2, np.float32),
    "level": (BANDS, np.float16),
    "deficit": (BANDS, np.float16),
}


def generate(out, workers, limit=None):
    reg = json.loads((out / "registration.json").read_text())
    cache = out / "cache"
    cache.mkdir(exist_ok=limit is not None)
    most = int((CONFIG["sequence_seconds"] + 0.5) * 48000 / 128) + 2
    for split, key in (
        ("train", "sequences_per_train_work"),
        ("validation", "sequences_per_validation_work"),
    ):
        works = [w for w in reg["works"] if w["split"] == split][:limit]
        capacity = len(works) * CONFIG[key] * most
        arrays = {
            k: np.lib.format.open_memmap(cache / f"{split}-{k}.npy", "w+", dt, (capacity, d))
            for k, (d, dt) in SHAPES.items()
        }
        index, sequences, provenance = 0, [], {}
        tasks = [(w, CONFIG[key], i, CONFIG["seed"]) for i, w in enumerate(works)]
        with ProcessPoolExecutor(workers) as pool:
            for work_hash, seqs, prov in pool.map(_sequences, tasks, chunksize=1):
                provenance[work_hash] = prov
                kept = [p for p in prov if "error" not in p]
                for seq, meta in zip(seqs, kept, strict=True):
                    n = len(seq[0])
                    for name, value in zip(p109.KEYS, seq, strict=True):
                        arrays[name][index : index + n] = value
                    sequences.append({**meta, "work": work_hash, "start": index, "frames": n})
                    index += n
        for arr in arrays.values():
            arr.flush()
        (cache / f"{split}-sequences.json").write_text(
            json.dumps({"frames": index, "sequences": sequences})
        )
        (cache / f"{split}-provenance.json").write_text(json.dumps(provenance))
        print(
            json.dumps(
                {"split": split, "works": len(works), "sequences": len(sequences), "frames": index}
            )
        )


def _load(cache, split):
    meta = json.loads((cache / f"{split}-sequences.json").read_text())
    data = {k: np.load(cache / f"{split}-{k}.npy", mmap_mode="r") for k in SHAPES}
    return data, meta["sequences"]


def _assemble(data, rows, use_clean, gain):
    """Batch inputs/targets for absolute frame rows [batch, window] (p109._batch semantics
    with per-stream identity flags and gains)."""
    pick = use_clean[:, None, None]
    x = np.where(pick, data["xc"][rows], data["xd"][rows]).astype(np.float32)
    r = np.where(pick, data["rc"][rows], data["rd"][rows]).astype(np.float32)
    level = torch.from_numpy(np.asarray(data["level"][rows], np.float32))
    active = level > math.log10(ACTIVE)
    t = torch.from_numpy(np.asarray(data["deficit"][rows], np.float32))
    floor = torch.log10(10**level * p109.DEFICIT_FLOOR_REL + LOG_FLOOR)
    t = torch.where(torch.from_numpy(use_clean)[:, None, None], floor, t)
    r = torch.from_numpy(r)
    g = torch.from_numpy(gain.astype(np.float32))[:, None] / 10
    lv = r[..., 0] + g
    inputs = torch.cat([torch.from_numpy(x), (lv / 10)[..., None], r[..., 1:2]], -1)
    return inputs, t + g[..., None], active, lv


class Streams:
    """Arm-independent schedule: which sequence/window each batch slot reads next.

    Both arms construct this with the same seed and therefore read identical windows,
    identity flags and gains at every step. ``fresh`` marks slots whose window is the
    first of a newly drawn sequence (zero state in both arms).
    """

    def __init__(self, sequences, weights, batch, rng):
        self.seqs, self.rng = sequences, rng
        self.cdf = np.cumsum(weights / weights.sum())
        self.slot = [self._draw(initial=True) for _ in range(batch)]

    def _draw(self, initial=False):
        i = int(min(np.searchsorted(self.cdf, self.rng.random()), len(self.cdf) - 1))
        count = windows_in(self.seqs[i]["frames"])
        k = int(self.rng.integers(count)) if initial else 0  # Desynchronize the first draws.
        clean = bool(self.rng.random() < CONFIG["identity_share"])
        gain = float(self.rng.uniform(-CONFIG["gain_augment_db"], CONFIG["gain_augment_db"]))
        return {"seq": i, "k": k, "count": count, "clean": clean, "gain": gain, "fresh": True}

    def batch(self):
        rows = np.stack(
            [
                self.seqs[s["seq"]]["start"]
                + s["k"] * CONFIG["advance"]
                + np.arange(CONFIG["window"])
                for s in self.slot
            ]
        )
        fresh = np.array([s["fresh"] for s in self.slot])
        clean = np.array([s["clean"] for s in self.slot])
        gain = np.array([s["gain"] for s in self.slot])
        return rows, fresh, clean, gain

    def advance(self):
        for j, s in enumerate(self.slot):
            s["k"] += 1
            s["fresh"] = False
            if s["k"] >= s["count"]:
                self.slot[j] = self._draw()


def forward(model, x, state, arm, fresh):
    """Run one 256-frame window; returns outputs and the state after 224 frames."""
    if arm == "carried" and state is not None:
        keep = torch.from_numpy(~fresh).to(state.dtype)[None, :, None]
        state = state * keep  # Fresh sequences start from zero in both arms.
    else:
        state = None
    a = CONFIG["advance"]
    y1, mid = model(x[:, :a], state)
    y2, _ = model(x[:, a:], mid)
    return torch.cat([y1, y2], 1), mid.detach()


def validate(model, data, sequences, context=None):
    """Monitoring: level L1 dB of each validation sequence as one degraded-input stream
    (or bounded context), after the first warmup, and by 5-s stream position."""
    model.eval()
    totals, parts = [], {}
    with torch.no_grad():
        for s in sequences:
            rows = np.arange(s["start"], s["start"] + s["frames"])[None]
            x, t, a, r = _assemble(data, rows, np.array([False]), np.array([0.0]))
            if context is None:
                y, _ = model(x)
            else:
                y = torch.as_tensor(_bounded(model, x[0].numpy(), *context))[None]
            err = (10 * (y + r[..., None] - t)).abs()
            mask = a.clone()
            mask[:, : CONFIG["warmup_frames"]] = False
            totals.append(float((err * mask).sum() / mask.sum().clamp_min(1)))
            per = int(5 * s["rate"] / 128)
            for b in range(0, s["frames"], per):
                m = mask[:, b : b + per]
                if m.sum() > 0:
                    parts.setdefault(b // per, []).append(
                        float((err[:, b : b + per] * m).sum() / m.sum())
                    )
    model.train()
    return {
        "level_db": float(np.mean(totals)),
        "by_5s": {str(k): float(np.mean(v)) for k, v in sorted(parts.items())},
    }


def _bounded(model, x, period, warmup):
    """Bounded-context outputs (relative units) for feature rows x [frames, 131]."""
    n, half = len(x), period // 2
    y0 = ef._chunked(model, x, list(range(0, n, period)))
    y1 = ef._chunked(model, x, [0, *range(half, n, period)])
    a0, a1 = ef.context_ages(n, period)
    w0, w1 = ef.context_weight(a0, period, warmup), ef.context_weight(a1, period, warmup)
    early = np.arange(n) < half
    w0, w1 = np.where(early, 1.0, w0), np.where(early, 0.0, w1)
    return (w0[:, None] * y0 + w1[:, None] * y1).astype(np.float32)


def train(out, arm, seed, steps=None):
    torch.set_num_threads(int(os.environ.get("P117_THREADS", "2")))
    reg = json.loads((out / "registration.json").read_text())
    if arm not in CONFIG["arms"]:
        raise SystemExit("unregistered arm")
    directory = out / "training" / f"{arm}-{seed}"
    directory.mkdir(parents=True, exist_ok=steps is not None)
    data, sequences = _load(out / "cache", "train")
    val, val_seqs = _load(out / "cache", "validation")
    weight = {w["audio_sha256"]: w["sampling_weight"] for w in reg["works"]}
    per_work = Counter(s["work"] for s in sequences)
    weights = np.array([weight[s["work"]] / per_work[s["work"]] for s in sequences], np.float64)
    torch.manual_seed(seed)
    model = EnvelopePredictor("band", CONFIG["hidden"], CONFIG["layers"])
    opt = torch.optim.AdamW(model.parameters(), CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    total = steps or CONFIG["steps"]
    # Arm-independent RNG: both arms read identical windows, flags and gains.
    streams = Streams(
        sequences, weights, CONFIG["batch"], np.random.default_rng([CONFIG["seed"], seed])
    )

    def snapshot(step):
        return {
            "step": step,
            "val_stream": validate(model, val, val_seqs),
            "val_bounded": validate(model, val, val_seqs, tuple(CONFIG["context"])),
        }

    history, started, state = [snapshot(0)], time.time(), None
    for step in range(1, total + 1):
        lr = CONFIG["lr_final"] + (CONFIG["lr"] - CONFIG["lr_final"]) * 0.5 * (
            1 + math.cos(math.pi * (step - 1) / total)
        )
        for group in opt.param_groups:
            group["lr"] = lr
        rows, fresh, clean, gain = streams.batch()
        x, t, a, r = _assemble(data, rows, clean, gain)
        y, state = forward(model, x, state, arm, fresh)
        loss, level, _change = envelope_loss(
            y, t, a, r, CONFIG["warmup_frames"], CONFIG["diff_weight"]
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])
        opt.step()
        streams.advance()
        if step % 1024 == 0 or steps is not None:
            with (directory / "train.log").open("a") as log:
                log.write(
                    json.dumps(
                        {
                            "step": step,
                            "level_db": float(level),
                            "fresh": int(fresh.sum()),
                            "seconds": time.time() - started,
                        }
                    )
                    + "\n"
                )
        if step % 8192 == 0:
            history.append(snapshot(step))
            (directory / "history.json").write_text(json.dumps(history, indent=1))
    if steps is not None:
        return model, history
    torch.save(
        {"model": model.state_dict(), "arm": arm, "seed": seed, "config": CONFIG},
        directory / "endpoint.pth",
    )
    if history[-1]["step"] != total:
        history.append(snapshot(total))
    (directory / "history.json").write_text(json.dumps(history, indent=1))
    (directory / "complete.json").write_text(
        json.dumps(
            {
                "endpoint_sha256": p108.sha(directory / "endpoint.pth"),
                "seconds": time.time() - started,
                "parameters": parameter_count(model),
            }
        )
    )
    print(json.dumps(history[-1]["val_stream"]["level_db"]))


def export(out):
    """Streaming and bounded artifacts for every registered arm and seed."""
    (out / "artifacts").mkdir(exist_ok=False)
    arts = {}
    for arm in CONFIG["arms"]:
        for seed in CONFIG["train_seeds"]:
            d = out / "training" / f"{arm}-{seed}"
            receipt = json.loads((d / "complete.json").read_text())
            if p108.sha(d / "endpoint.pth") != receipt["endpoint_sha256"]:
                raise ValueError("endpoint drift")
            state = torch.load(d / "endpoint.pth", map_location="cpu", weights_only=False)
            model = EnvelopePredictor("band", CONFIG["hidden"], CONFIG["layers"])
            model.load_state_dict(state["model"])
            for kind, context in (("stream", None), ("bounded", CONFIG["context"][0])):
                path = out / "artifacts" / f"p117-{arm}-{seed}-{kind}.sxenv"
                write(
                    model.eval(),
                    "deficit",
                    path,
                    warmup_frames=CONFIG["warmup_frames"],
                    fill_gate_db=tuple(CONFIG["gate_db"]),
                    context_period_frames=context,
                    provenance={"checkpoint_sha256": receipt["endpoint_sha256"], "study": "P117"},
                )
                arts[f"{arm}-{seed}-{kind}"] = {"path": str(path), "sha256": p108.sha(path)}
    (out / "evaluation-frozen.json").write_text(
        json.dumps({"artifacts": arts, "frozen": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1)
    )
    print(json.dumps({k: v["sha256"][:12] for k, v in arts.items()}))


def smoke(out, workers):
    """Generate two works per split and check the arms are matched: identical windows at
    every step, identical losses while every slot is fresh, divergence once state carries."""
    generate(out, workers, limit=2)
    data, sequences = _load(out / "cache", "train")
    trace = {}
    for arm in CONFIG["arms"]:
        torch.manual_seed(1)
        model = EnvelopePredictor("band", CONFIG["hidden"], CONFIG["layers"])
        streams = Streams(
            sequences, np.ones(len(sequences)), 8, np.random.default_rng([CONFIG["seed"], 1])
        )
        state, steps = None, []
        with torch.no_grad():
            for _ in range(4):
                rows, fresh, clean, gain = streams.batch()
                x, t, a, r = _assemble(data, rows, clean, gain)
                y, state = forward(model, x, state, arm, fresh)
                loss = float(envelope_loss(y, t, a, r, CONFIG["warmup_frames"])[0])
                steps.append((rows.copy(), bool(fresh.all()), loss))
                streams.advance()
        trace[arm] = steps
    for (rc, all_fresh, lc), (rr, _, lr) in zip(trace["carried"], trace["restart"], strict=True):
        if not np.array_equal(rc, rr):
            raise AssertionError("arms read different windows")
        if all_fresh and lc != lr:
            raise AssertionError("arms differ while every slot is fresh")
    if trace["carried"][1][2] == trace["restart"][1][2]:
        raise AssertionError("carried state had no effect on the second window")
    print(
        json.dumps(
            {"smoke": "ok", "losses": {k: [round(s[2], 4) for s in v] for k, v in trace.items()}}
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("register", "smoke", "generate", "train", "export"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=CONFIG["arms"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=14)
    a = parser.parse_args()
    if a.stage == "register":
        register(a.out)
    elif a.stage == "smoke":
        smoke(a.out, a.workers)
    elif a.stage == "generate":
        generate(a.out, a.workers)
    elif a.stage == "train":
        if a.arm is None or a.seed not in CONFIG["train_seeds"]:
            raise SystemExit("train requires a registered --arm and --seed")
        train(a.out, a.arm, a.seed)
    else:
        export(a.out)


if __name__ == "__main__":
    main()
