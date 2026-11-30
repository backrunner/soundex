"""P121: learned stereo-side restoration for the retained treble.

P120 showed that delayed-mid synthesis restores collapsed treble width when its
target is right (oracle), but that no zero-training statistic separates codec
channel coupling from naturally narrow treble: a permissive gate harmed clean
input and the TRAIN-calibrated gate kept little of the gain. P121 learns the
target: a causal GRU reads the input's mid and side spectra and predicts, per
half-ERB band >= 4 kHz, the reference side energy the input lacks.

* Data: the P115 work pool, splits and genre-tempered weights (rights-accepted
  TRAIN works only); stereo works; 2-4 s crops through all nine non-held-out
  codecs; two 256-frame segments per crop and codec; half the P115 segment
  budget (storage).
* Target: log10 max(side_ref - side_input, 1e-3 side_ref); identity items
  (25%) use the floor. Supervised only where the reference side is active and
  the band's mid survived the codec (input mid >= -10 dB of the reference), so
  this stage restores the retained treble and leaves missing bands to the
  envelope fill.
* Loss: the P108 L1 dB objective with the adjacent-frame term; recipe as P113.

Final endpoints only. SPDX-License-Identifier: Apache-2.0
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
from models.envelope_predictor import (  # noqa: E402
    ACTIVE,
    BANDS,
    LOG_FLOOR,
    band_matrix,
    envelope_loss,
    parameter_count,
    stft_power,
)
from models.stereo_predictor import StereoPredictor, ms_features  # noqa: E402
from scripts import run_envelope_diverse_p115 as p115  # noqa: E402
from scripts import run_envelope_p108 as p108  # noqa: E402

REPO = p108.REPO
P115_RUN = REPO / "data/runs/envelope-diverse-p115-20261129"
DEFICIT_FLOOR_REL = 1e-3
RETAINED_DB = -10.0
CONFIG = {
    **{
        k: p115.CONFIG[k]
        for k in (
            "segment_frames",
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
            "layers",
            "crop_seconds",
            "segments_per_row",
        )
    },
    "seed": 121,
    "hidden": 128,
    "target_segments": 66178,  # Half of P115's 132,356 (storage).
    "crops_per_work": 4,
    "retained_db": RETAINED_DB,
    "deficit_floor_rel": DEFICIT_FLOOR_REL,
    "train_seeds": [1, 2],
}
RULES = (
    "Prospective, registered before data generation. (1) Learning: final validation side-deficit "
    "error on degraded input below its step-0 value, in both seeds. Evaluation rules (stereo-width, "
    "hole and P107 rulers; clean-input guard against envelope-only; native correspondence) are "
    "registered separately before any panel is scored. Final endpoints only; no promotion."
)
KEYS = ("xd", "rd", "xc", "rc", "side_ref", "side_deg", "mid_ref", "mid_deg")
SHAPES = {
    "xd": (258, np.float16),
    "rd": (2, np.float32),
    "xc": (258, np.float16),
    "rc": (2, np.float32),
    "side_ref": (BANDS, np.float16),
    "side_deg": (BANDS, np.float16),
    "mid_ref": (BANDS, np.float16),
    "mid_deg": (BANDS, np.float16),
}


def register(out):
    reg115 = json.loads((P115_RUN / "registration.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    code = [
        Path(__file__).resolve(),
        ROOT / "models/stereo_predictor.py",
        ROOT / "models/envelope_predictor.py",
    ]
    train = [w for w in reg115["works"] if w["split"] == "train"]
    registration = {
        "study": "p121-stereo-ms",
        "registered": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": CONFIG,
        "rules": RULES,
        "works": reg115["works"],
        "segments_per_train_work": CONFIG["target_segments"] / len(train),
        "pool_from": str(P115_RUN / "registration.json"),
        "pool_sha256": p108.sha(P115_RUN / "registration.json"),
        "profile": str(p115.PROFILE),
        "profile_sha256": p108.sha(p115.PROFILE),
        "ffmpeg": p115.FFMPEG,
        "code_sha256": {str(p.relative_to(REPO)): p108.sha(p) for p in code},
    }
    (out / "registration.json").write_text(json.dumps(registration, indent=1))
    print(json.dumps({"works": len(reg115["works"]), "train": len(train)}))


def _ms(stereo):
    left, right = stft_power(stereo[:, 0])[1], stft_power(stereo[:, 1])[1]
    mid, side = (left + right) / 2, (left - right) / 2
    from models.envelope_predictor import CALIBRATION

    return np.abs(mid) ** 2 * CALIBRATION, np.abs(side) ** 2 * CALIBRATION


def _generate(task):
    work, quota, index, seed = task
    os.environ["PATH"] = str(Path(p115.FFMPEG).parent) + os.pathsep + os.environ["PATH"]
    recipe = load_recipe_from_profile(p115.PROFILE)
    codecs = [c for c in recipe.codecs if not c.held_out]
    rng = np.random.default_rng([seed, int(work["audio_sha256"][:12], 16)])
    info = sf.info(work["path"])
    if info.channels < 2:
        return work["audio_sha256"], [], [{"error": "mono source"}]
    sr, total = info.samplerate, info.frames
    per_crop = len(codecs) * CONFIG["segments_per_row"]
    crops = max(CONFIG["crops_per_work"], math.ceil((quota or 0) / per_crop) + 1)
    segs, prov = [], []
    for c, frac in enumerate(np.sort(rng.uniform(0.05, 0.95, crops))):
        seconds = rng.uniform(*CONFIG["crop_seconds"]) + 0.5
        frames = int(seconds * sr)
        start = int(frac * max(total - frames, 0))
        audio, _ = sf.read(
            work["path"], start=start, frames=frames, dtype="float32", always_2d=True
        )
        if len(audio) < frames // 2:
            continue
        rate = (44100, 48000)[(index + c) % 2]
        g = math.gcd(sr, rate)
        clean = np.ascontiguousarray(
            resample_poly(audio[:, :2], rate // g, sr // g, axis=0), np.float32
        )
        for codec in codecs:
            try:
                pair = align_codec_pair(
                    clean, encode_decode_ffmpeg(clean, rate, codec), rate, recipe
                )
            except Exception as error:  # Retained as provenance, never silently dropped.
                prov.append({"crop": c, "codec": codec.id, "error": str(error)})
                continue
            pm_d, ps_d = _ms(pair.degraded.astype(np.float64))
            pm_c, ps_c = _ms(pair.clean.astype(np.float64))
            xd, rd = ms_features(pm_d, ps_d, rate)
            xc, rc = ms_features(pm_c, ps_c, rate)
            m = band_matrix(rate)
            bands = [np.log10(p @ m + LOG_FLOOR) for p in (ps_c, ps_d, pm_c, pm_d)]
            count = len(xd) - CONFIG["segment_frames"]
            if count <= 0:
                continue
            for s in np.sort(
                rng.choice(count, min(CONFIG["segments_per_row"], count), replace=False)
            ):
                sl = slice(s, s + CONFIG["segment_frames"])
                segs.append(
                    (
                        xd[sl, :258].astype(np.float16),
                        np.stack([rd[sl], xd[sl, 259]], -1).astype(np.float32),
                        xc[sl, :258].astype(np.float16),
                        np.stack([rc[sl], xc[sl, 259]], -1).astype(np.float32),
                        *(b[sl].astype(np.float16) for b in bands),
                    )
                )
            prov.append(
                {
                    "crop": c,
                    "start": start,
                    "rate": rate,
                    "codec": codec.id,
                    "offset": int(pair.offset_samples),
                }
            )
    if quota is not None and len(segs) > quota:
        keep = np.sort(rng.choice(len(segs), quota, replace=False))
        segs = [segs[i] for i in keep]
    return work["audio_sha256"], segs, prov


def generate(out, workers, limit=None):
    reg = json.loads((out / "registration.json").read_text())
    cache = out / "cache"
    cache.mkdir(exist_ok=limit is not None)
    for split in ("train", "validation"):
        works = [w for w in reg["works"] if w["split"] == split][:limit]
        quota = math.ceil(reg["segments_per_train_work"]) if split == "train" else 40
        capacity = len(works) * quota
        arrays = {
            k: np.lib.format.open_memmap(
                cache / f"{split}-{k}.npy", "w+", dt, (capacity, CONFIG["segment_frames"], d)
            )
            for k, (d, dt) in SHAPES.items()
        }
        meta, provenance, index = [], {}, 0
        with ProcessPoolExecutor(workers) as pool:
            for work_hash, segs, prov in pool.map(
                _generate, [(w, quota, i, CONFIG["seed"]) for i, w in enumerate(works)], chunksize=1
            ):
                provenance[work_hash] = prov
                for seg in segs:
                    for key, value in zip(KEYS, seg, strict=True):
                        arrays[key][index] = value
                    meta.append(work_hash)
                    index += 1
        for arr in arrays.values():
            arr.flush()
        (cache / f"{split}-count.json").write_text(json.dumps({"count": index, "works": meta}))
        (cache / f"{split}-provenance.json").write_text(json.dumps(provenance))
        print(json.dumps({"split": split, "works": len(works), "segments": index}))


def _load(cache, split):
    count = json.loads((cache / f"{split}-count.json").read_text())["count"]
    return {k: np.load(cache / f"{split}-{k}.npy", mmap_mode="r")[:count] for k in KEYS}


def _batch(data, idx, share, gain_db, rng):
    use_clean = rng.random(len(idx)) < share
    pick = use_clean[:, None, None]
    x = np.where(pick, data["xc"][idx], data["xd"][idx]).astype(np.float32)
    r = torch.from_numpy(np.where(pick, data["rc"][idx], data["rd"][idx]).astype(np.float32))
    side_ref = torch.from_numpy(np.asarray(data["side_ref"][idx], np.float32))
    side_deg = torch.from_numpy(np.asarray(data["side_deg"][idx], np.float32))
    mid_ref = torch.from_numpy(np.asarray(data["mid_ref"][idx], np.float32))
    mid_deg = torch.from_numpy(np.asarray(data["mid_deg"][idx], np.float32))
    clean = torch.from_numpy(use_clean)[:, None, None]
    floor = torch.log10(10**side_ref * DEFICIT_FLOOR_REL + LOG_FLOOR)
    deficit = torch.log10(
        torch.clamp(10**side_ref - 10**side_deg, min=0.0)
        + 10**side_ref * DEFICIT_FLOOR_REL
        + LOG_FLOOR
    )
    target = torch.where(clean, floor, deficit)
    retained = (10 * (mid_deg - mid_ref) >= RETAINED_DB) | clean
    active = (side_ref > math.log10(ACTIVE)) & retained
    g = torch.from_numpy(rng.uniform(-gain_db, gain_db, (len(idx), 1)).astype(np.float32)) / 10
    lv = r[..., 0] + g
    inputs = torch.cat([torch.from_numpy(x), (lv / 10)[..., None], r[..., 1:2]], -1)
    return inputs, target + g[..., None], active, lv


def _validate(model, data, share):
    model.eval()
    rng, vals = np.random.default_rng(0), []
    with torch.no_grad():
        for start in range(0, len(data["xd"]), 256):
            idx = np.arange(start, min(start + 256, len(data["xd"])))
            x, t, a, r = _batch(data, idx, share, 0.0, rng)
            y, _ = model(x)
            vals.append(
                float(envelope_loss(y, t, a, r, CONFIG["warmup_frames"], 0.0)[1]) * len(idx)
            )
    model.train()
    return sum(vals) / len(data["xd"])


def train(out, seed):
    torch.set_num_threads(int(os.environ.get("P121_THREADS", "4")))
    reg = json.loads((out / "registration.json").read_text())
    directory = out / "training" / f"stereo-{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    data, val = _load(out / "cache", "train"), _load(out / "cache", "validation")
    work_of = json.loads((out / "cache/train-count.json").read_text())["works"]
    weight = {w["audio_sha256"]: w["sampling_weight"] for w in reg["works"]}
    per_work = Counter(work_of)
    probs = np.array([weight[h] / per_work[h] for h in work_of], np.float64)
    cdf = np.cumsum(probs / probs.sum())
    torch.manual_seed(seed)
    model = StereoPredictor(CONFIG["hidden"], CONFIG["layers"])
    opt = torch.optim.AdamW(model.parameters(), CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    steps, rng = CONFIG["steps"], np.random.default_rng([CONFIG["seed"], seed])

    def snapshot(step):
        return {
            "step": step,
            "val_degraded": _validate(model, val, 0.0),
            "val_identity": _validate(model, val, 1.0),
        }

    history, started = [snapshot(0)], time.time()
    for step in range(1, steps + 1):
        lr = CONFIG["lr_final"] + (CONFIG["lr"] - CONFIG["lr_final"]) * 0.5 * (
            1 + math.cos(math.pi * (step - 1) / steps)
        )
        for group in opt.param_groups:
            group["lr"] = lr
        idx = np.sort(np.minimum(np.searchsorted(cdf, rng.random(CONFIG["batch"])), len(cdf) - 1))
        x, t, a, r = _batch(data, idx, CONFIG["identity_share"], CONFIG["gain_augment_db"], rng)
        y, _ = model(x)
        loss, level, _ = envelope_loss(y, t, a, r, CONFIG["warmup_frames"], CONFIG["diff_weight"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])
        opt.step()
        if step % 1024 == 0:
            with (directory / "train.log").open("a") as log:
                log.write(
                    json.dumps(
                        {"step": step, "level_db": float(level), "seconds": time.time() - started}
                    )
                    + "\n"
                )
        if step % 8192 == 0:
            history.append(snapshot(step))
            (directory / "history.json").write_text(json.dumps(history, indent=1))
    torch.save(
        {"model": model.state_dict(), "seed": seed, "config": CONFIG}, directory / "endpoint.pth"
    )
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
    print(json.dumps(history[-1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("register", "smoke", "generate", "train"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=14)
    a = parser.parse_args()
    if a.stage == "register":
        register(a.out)
    elif a.stage == "smoke":
        generate(a.out, a.workers, limit=2)
    elif a.stage == "generate":
        generate(a.out, a.workers)
    else:
        if a.seed not in CONFIG["train_seeds"]:
            raise SystemExit("unregistered seed")
        train(a.out, a.seed)


if __name__ == "__main__":
    main()
