"""Frozen native magnitudes and crossover weights for paired TRAIN crops."""

import argparse
import fcntl
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import torch

from evaluation.native_shape_inputs import extract, fingerprint, paired_features
from evaluation.reporting import sha256_file
from evaluation.rust_bridge import write_sxa
from models.fused_spectrum import BURN
from scripts.audit_phase_transport import execute
from scripts.run_consistency_followup import read, registered
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import batch_pool, clips_for


def trace_arrays(traces):
    observed = np.asarray([h["features"] for h in traces], np.float32).reshape(-1, 2, 129)
    weights = np.asarray([h["dsp"][0]["magnitude_weights"] for h in traces], np.float32)
    return observed[BURN:-1, 0], weights[BURN:-1]


def collect_one(args):
    binary, graph, identity, dry, clean, rate = args
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_sxa(d / "input.sxa", dry, rate)
        _, report = execute(binary, graph, d / "input.sxa", d / "stage", "stages")
        observed, weights = trace_arrays(report["traces"])
    truth = extract(binary, identity, torch.from_numpy(clean), rate)[0, BURN:-1]
    if not (
        observed.shape == truth.shape == weights.shape
        and np.isfinite(truth).all()
        and np.all((weights >= 0) & (weights <= 1))
    ):
        raise ValueError("invalid native paired spectra")
    return observed, weights, truth


def materialize(root, prior, evidence, seed, workers):
    c = read(prior / "registration.json")
    checked_receipt(evidence / "support-inputs.json")
    plan = dict(
        seed=seed,
        parent=sha256_file(prior / "registration.json"),
        source=sha256_file(Path(__file__)),
        previous=sha256_file(evidence / "support-inputs.json"),
        scope="Extract the complete fixed schedule's original clean Rust magnitudes and native effective weights. Verify paired PCM, features, original alignment and all previously traced first/last slots before any optimization.",
    )
    directory = root / "features" / seed
    directory.mkdir(parents=True, exist_ok=True)
    registered(plan, directory / "plan.json")
    bank = c["schedules"][seed]
    clips = clips_for(root, c, seed, "inputs")
    files = [directory / "plan.json"]
    graph = c["controls"][next(iter(c["origins"]))]
    with ProcessPoolExecutor(workers) as pool:
        for offset in range(0, len(bank), 4):
            items = batch_pool(bank[offset : offset + 4], clips)
            features = paired_features(Path(c["prior"]), c, seed, offset, items)
            for index, ((obj, _), x) in enumerate(zip(items, features, strict=True), offset):
                b = obj.batch
                paired = ~b["identity"].bool()
                dry, clean = b["pcm"][paired], b["pcm"][~paired]
                rates = b["rate"][paired].reshape(-1)
                if not torch.equal(
                    b["clean_wave"][paired, 128:], clean[:, :-128]
                ) or not torch.equal(rates, b["rate"][~paired].reshape(-1)):
                    raise ValueError("paired original timeline or rate drift")
                cases = [
                    (
                        c["binary"],
                        graph,
                        c["controls"]["identity_dsp"],
                        d.numpy(),
                        t.numpy(),
                        int(r),
                    )
                    for d, t, r in zip(dry, clean, rates, strict=True)
                ]
                result = list(pool.map(collect_one, cases))
                observed, weights, truth = map(np.stack, zip(*result, strict=True))
                np.testing.assert_array_equal(observed, x[:, 0, BURN:-1].numpy())
                if index < 4 or index >= len(bank) - 4:
                    for j in range(len(x)):
                        with np.load(
                            evidence / "support-inputs" / f"{seed}-{index:03d}-{j}.npz"
                        ) as z:
                            for key, val in (
                                ("observed", observed),
                                ("weights", weights),
                                ("truth", truth),
                            ):
                                np.testing.assert_array_equal(val[j], z[key])
                dest = directory / f"{index:03d}.npz"
                values = dict(
                    weights=weights,
                    truth=truth,
                    rates=rates.numpy(),
                    clean=[fingerprint(p) for p in clean],
                    dry=[fingerprint(p) for p in dry],
                )
                if dest.exists():
                    # A resumed extraction must reproduce the existing batch exactly.
                    with np.load(dest) as old:
                        for key, value in values.items():
                            np.testing.assert_array_equal(old[key], value)
                else:
                    with NamedTemporaryFile(dir=directory) as tmp:
                        np.savez_compressed(tmp, **values)
                        tmp.flush()
                        os.link(tmp.name, dest)
                files.append(dest)
            if (offset + 4) % 32 == 0:
                print(seed, offset + 4, "of", len(bank), "native batches", flush=True)
    receipt(files, root / f"features-{seed}.json")


def feature_batches(root, prior, c, seed, offset, items):
    features = paired_features(prior, c, seed, offset, items)
    manifest = read(root / f"features-{seed}.json")["files"]
    result = []
    for i, ((obj, _), x) in enumerate(zip(items, features, strict=True), offset):
        b = obj.batch
        paired = ~b["identity"].bool()
        file = root / "features" / seed / f"{i:03d}.npz"
        if sha256_file(file) != manifest[str(file)]:
            raise ValueError("native feature archive differs from the sealed batch")
        with np.load(file) as data:
            for key, selection in (("dry", paired), ("clean", ~paired)):
                if [fingerprint(p) for p in b["pcm"][selection]] != list(data[key]):
                    raise ValueError("native target PCM drift")
            np.testing.assert_array_equal(data["rates"], b["rate"][paired].reshape(-1).numpy())
            result.append((x, torch.from_numpy(data["truth"]), torch.from_numpy(data["weights"])))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "prior", "evidence"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", required=True, choices=("851", "852"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(1)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"features-{args.seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        materialize(root, args.prior.resolve(), args.evidence.resolve(), args.seed, args.workers)
