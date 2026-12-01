"""Source-locked, input-only Rust frame features for the P88 auxiliary forward."""

import hashlib
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from evaluation.adapter_runtime import environment
from evaluation.rust_bridge import write_sxa
from scripts.run_consistency_followup import read


def extract(binary, graph, pcm, rate):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_sxa(d / "input.sxa", pcm.numpy(), int(rate))
        subprocess.run(
            [binary, graph, d / "input.sxa", d / "output.sxa", d / "runtime.json", "1", "trace"],
            env=environment(),
            capture_output=True,
            check=True,
        )
        meta = read(d / "runtime.json")
        if (
            meta["channels"] != 1
            or meta["sample_rate"] != int(rate)
            or not meta["finite"]
            or meta["condition_ablation"] != "native"
            or meta["fusion_ablation"] != "current"
        ):
            raise ValueError("unexpected native frontend path")
        x = (
            np.asarray([r["features"] for r in meta["traces"]], dtype=np.float32)
            .reshape(-1, 2, 129)
            .transpose(1, 0, 2)
        )
        if x.shape[1] * 128 != len(pcm) or not np.isfinite(x).all():
            raise ValueError("invalid native feature coverage")
        return x


def fingerprint(pcm):
    return hashlib.sha256(pcm.contiguous().numpy().tobytes()).hexdigest()


def paired_features(root, c, seed, first, items, *, collect=False, clean=False):
    paths = root / "features" / seed
    paths.mkdir(parents=True, exist_ok=True)
    results = []
    for index, (objective, _) in enumerate(items, first):
        b = objective.batch
        role = b["identity"].bool() if clean else ~b["identity"].bool()
        data = b["pcm"][role]
        rates = b["rate"][role].reshape(-1).numpy()
        path = paths / f"{index:03d}.npz"
        hashes = [fingerprint(pcm) for pcm in data]
        if collect:
            if path.exists():
                raise ValueError("registered fit features already collected")
            with ThreadPoolExecutor(max_workers=5) as pool:
                calls = [
                    pool.submit(
                        extract, c["binary"], c["control_graphs"]["identity_dsp"], pcm, rate
                    )
                    for pcm, rate in zip(data, rates, strict=True)
                ]
                features = np.stack([f.result() for f in calls])
            with path.open("xb") as f:
                np.savez(f, features=features, hashes=hashes, rates=rates)
        with np.load(path, allow_pickle=False) as stored:
            if list(stored["hashes"]) != hashes or not np.array_equal(stored["rates"], rates):
                raise ValueError("registered TRAIN feature crop or rate drift")
            x = torch.from_numpy(stored["features"])
            if x.shape != b["x"][role].shape:
                raise ValueError("registered TRAIN feature shape drift")
            results.append(x)
    return results
