"""P103 work-isolated sampling and exact single-bin native marginal supervision."""

import argparse
import itertools
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from data.causal_study import load_sources
from evaluation.longform_review import aliases, digest, history_files
from evaluation.rendered_patch import HOPS, linear, native_arrays, player
from evaluation.reporting import sha256_file
from evaluation.restoration_panel import SIZES
from evaluation.rust_bridge import write_sxa
from models.bin_action import predictors
from models.fused_spectrum import BURN
from scripts.audit_crossover_attribution import replay
from scripts.audit_fused_spectrum import snapshot
from scripts.review_bin_actions import arrays_for_head
from scripts.run_anchored_pilot import verify
from scripts.run_band_training import jsonl
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import POLICY
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import closure
from scripts.run_signed_correction import inventory
from scripts.summarize_guarded_transfer import unique_seconds

WINDOW = slice(BURN * 128, (HOPS - 1) * 128)
REFERENCE = slice((BURN - 1) * 128, (HOPS - 2) * 128)


def select_cases(slots, dataset, components, count):
    by_corpus = defaultdict(lambda: defaultdict(list))
    for t in slots:
        row = dataset[t["spec"]["row_id"]]
        by_corpus[row["corpus"]][components[t["source"]]].append(t)
    selected = []
    for corpus, n in [("music_library", count * 4 // 5), ("speech_library", count // 5)]:
        buckets = [
            sorted(v, key=lambda t: digest([103, t["seed"], t["slot"]]))
            for _, v in sorted(by_corpus[corpus].items())
        ]
        spread = [t for layer in itertools.zip_longest(*buckets) for t in layer if t is not None]
        if len(spread) < n:
            raise ValueError(f"insufficient isolated {corpus} slots")
        selected.extend(spread[:n])
    return selected


def prepare(root, prior):
    checked_receipt(prior / "evidence-complete.json")
    prev = read(prior / "registration.json")
    verify(prev["hashes"])
    c = read(Path(prev["p96"]) / "registration.json")
    repo = Path(c["repository"])
    if not inventory(c):
        raise ValueError("reserved catalog inventory drift")
    dataset, _ = load_sources(list(map(Path, c["manifests"])))
    files = sorted(
        set(history_files(repo / "data")) | set((repo / "data/catalogs").glob("*.jsonl"))
    )
    universe = {frozenset(aliases(x)) for x in dataset.values()}
    for f in files:
        universe.update(frozenset(aliases(v)) for v in jsonl(f))
    blocked = closure(
        {("hash", u) for u in prev["panel_sources"]}
        | {k for f in c["evaluation_catalogs"] for v in jsonl(Path(f)) for k in aliases(v)},
        universe,
    )
    components = {}
    corpora = {}
    for t in prev["fit"]:
        src = t["source"]
        keys = aliases(dataset[t["spec"]["row_id"]])
        assert keys and not keys & blocked
        if src not in components:
            connected = closure(keys, universe)
            work = digest(sorted(connected))
            for typ, u in connected:
                if typ == "hash":
                    components[u] = work
        corpora[components[src]] = dataset[t["spec"]["row_id"]]["corpus"]
    cal = set()
    for corpus in set(corpora.values()):
        works = sorted(w for w, v in corpora.items() if v == corpus)
        cal.update(works[::4])
    tasks = []
    exposure = {}
    for s in prev["graphs"]:
        for role, n in [("fit", 80), ("cal", 20)]:
            pool = [
                t
                for t in prev["fit"]
                if t["seed"] == s and (components[t["source"]] in cal) == (role == "cal")
            ]
            chosen = select_cases(pool, dataset, components, n)
            vals = [dict(spec=t["spec"], row=dataset[t["spec"]["row_id"]]) for t in chosen]
            exposure[s + "/" + role] = dict(
                seconds=unique_seconds(vals, BURN - 1, HOPS - 1),
                recordings=len({t["source"] for t in chosen}),
                works=len({components[t["source"]] for t in chosen}),
            )
            tasks.extend(
                dict(
                    **t,
                    partition=role,
                    work=components[t["source"]],
                    corpus=dataset[t["spec"]["row_id"]]["corpus"],
                )
                for t in chosen
            )
    assert not {t["work"] for t in tasks if t["partition"] == "cal"} & {
        t["work"] for t in tasks if t["partition"] == "fit"
    }
    root.mkdir(parents=True, exist_ok=False)
    snapshot(root)
    hashes = {
        str(p): sha256_file(p)
        for p in [
            prior / "registration.json",
            prior / "evidence-complete.json",
            prior / "frozen.json",
            *(p for p in (root / "source/training").rglob("*.py")),
        ]
    }
    registered(
        dict(
            prior=str(prior),
            binary=prev["binary"],
            graphs=prev["graphs"],
            tasks=tasks,
            evaluation=prev["evaluation"],
            exposure=exposure,
            hashes=hashes,
            hypothesis="A per-bin causal veto trained on final Rust marginal HF power gains outperforms the same veto trained on original bin magnitude cost. Both arms add the same native full-PCM benefit on clean examples. Fixed P102 reversal candidates. Freeze endpoints before development.",
            budget="Per schedule 80 fit + 20 calibration crops, 4:1 music/speech in each. Calibration groups globally separated by connected works across schedules, within P102 fit sources. Each fit crop and each role samples up to 3 candidates per quartile of nonzero R/O amplitude distance (12 exact single-bin Rust interventions). Regress signed full-window physical power reduction. Weight each corpus 4:1, each role 1:1, each represented work equally within corpus-role, each represented crop equally within work, with inverse sampling to restore the within-crop candidate population. Exact ridge solution, 0.01 normalized penalty, 17 same features plus intercept. Fit scales only.",
            calibration="Each arm renders three thresholds: zero, 75th percentile of positive fit scores (at least zero), and block all. Choose minimum paired recording-mean native HF magnitude subject to both native clean HF and PCM means no higher than block-all. Ties favor more restrictive threshold. If selected veto is inert retain zero-threshold diagnostic. No development threshold selection.",
            gate="For each of four cross cells: rendered vs direct, P102 unfiltered three, its same-mask observation, and independently fitted P102 two. Final paired HF magnitude strictly lower and within-band shape-change and attack no higher; clean HF magnitude and full PCM no higher than direct and two. Include exact ties, activity, frozen P97, identity DSP, untreated, and operating-point diagnostics, both roles/raw/native, 16 stereo AAC rechecks, 2000 seed-71 paired recording bootstrap. No promotion or listener claim.",
        ),
        root / "registration.json",
    )


def read_pair(t):
    pair = {}
    for role, key in [("clean", "ref"), ("paired", "input")]:
        pcm, rate = sf.read(
            t[key], start=t["spec"]["start"], frames=HOPS * 128, always_2d=True, dtype="float32"
        )
        assert pcm.shape == (HOPS * 128, 1) and rate == t["rate"]
        pair[role] = pcm * 10 ** (t["spec"]["gain_db"] / 20)
    return pair


def hf_power(wave, target, rate):
    """Mean of three calibrated HF magnitude error powers on the rendered PCM."""
    w = wave[WINDOW].T.astype("d")
    t = target[REFERENCE].T.astype("d")
    values = []
    for size in SIZES:
        window = np.hanning(size + 1)[:-1]
        freq = np.fft.rfftfreq(size, 1 / rate)
        mf = freq >= 8000
        weights = np.full(mf.sum(), 2.0)
        weights[-1] = 1.0
        weights /= size * (window @ window)

        def magnitude(x, size=size, window=window, mf=mf):
            frames = np.lib.stride_tricks.sliding_window_view(x, size, axis=-1)[:, :: size // 4]
            return abs(np.fft.rfft(frames * window)[..., mf])

        values.append(np.mean(np.sum((magnitude(w) - magnitude(t)) ** 2 * weights, axis=-1)))
    return np.mean(values), np.mean((w - t) ** 2)


def sample_bins(delta, rng):
    candidates = np.flatnonzero(delta)
    groups = np.array_split(candidates[np.argsort(delta.ravel()[candidates], kind="stable")], 4)
    return [
        (np.unravel_index(i, delta.shape), len(g) / min(3, len(g)))
        for g in groups
        if len(g)
        for i in rng.choice(g, size=min(3, len(g)), replace=False)
    ]


def label_case(args):
    root, reg, t, o = args
    s = t["seed"]
    prior = Path(reg["prior"])
    binary = reg["binary"]
    rate = t["rate"]
    torch.set_num_threads(1)
    dest = root / "labels" / s / o / t["slot"]
    dest.mkdir(parents=True, exist_ok=True)
    mark = dest / "complete.json"
    if mark.exists():
        checked_receipt(mark)
        return mark
    pair = read_pair(t)
    saved = {}
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        src = d / "in.sxa"
        tape_graph = d / "tape.onnx"
        for role, pcm in pair.items():
            write_sxa(src, pcm, rate)
            _, trace = replay(binary, reg["graphs"][s][o], src, "current", "stages")
            obs, parent, patch = native_arrays(trace)
            if role == "clean":
                original = linear(obs[:, :, 0])
            tensors = arrays_for_head(obs, parent, trace)
            a, c, p, m = tensors
            previous = torch.where(m[:, -1:, None] > 0, m[:, None, :129], a[:, 0])
            features = predictors(a, p, previous, c)[0].numpy().reshape(HOPS, 1, 129, -1)
            tapes = []
            for arm in ("same_mask", "three"):
                graph = prior / "graphs" / s / arm / o / "diagnostic.onnx"
                _, tr = replay(binary, str(graph), src, "current", "stages")
                tapes.append(native_arrays(tr)[1])
                del tr
            base, full = tapes
            A, R = linear(base[:, :, 0]), linear(full[:, :, 0])
            diff = np.where(patch >= 0, abs(A - R), 0)
            picks = sample_bins(
                diff, np.random.default_rng(int(digest([103, s, o, t["slot"], role])[:12], 16))
            )
            tape_graph.write_bytes(player(base))
            zero, _ = replay(binary, str(tape_graph), src, POLICY, None)
            base_hf, base_pcm = hf_power(zero, pair["clean"], rate)
            records = []
            xs = []
            indices = []
            for (h, ch, k), inverse in picks:
                tape = base.copy()
                tape[h, ch, 0, k] = full[h, ch, 0, k]
                tape_graph.write_bytes(player(tape))
                wave, _ = replay(binary, str(tape_graph), src, POLICY, None)
                hfp, pcmp = hf_power(wave, pair["clean"], rate)
                pos = (h, ch, k)
                cal = (1 if k == 128 else 2) / (256 * 96 * (HOPS - 1 - BURN))
                direct = (A[pos] - R[pos]) * (A[pos] + R[pos] - 2 * original[pos]) * cal
                records.append([direct, base_hf - hfp, base_pcm - pcmp, inverse])
                xs.append(features[pos])
                indices.append([h, ch, k])
            saved[role + "_values"] = np.asarray(records, dtype="d").reshape(-1, 4)
            saved[role + "_x"] = np.asarray(xs, dtype="f").reshape(-1, 17)
            saved[role + "_indices"] = np.asarray(indices, dtype="i").reshape(-1, 3)
            saved[role + "_candidates"] = np.count_nonzero(diff)
    f = dest / "labels.npz"
    np.savez(f, **saved)
    receipt([f], mark)
    return mark


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "label"])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--prior", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    root = a.output.resolve()
    if a.mode == "prepare":
        return prepare(root, a.prior.resolve())
    reg = read(root / "registration.json")
    verify(reg["hashes"])
    checked_receipt(Path(reg["prior"]) / "frozen.json")
    assert Path(__file__).resolve().parents[1] == root / "source/training"
    tasks = [
        (root, reg, t, o)
        for t in reg["tasks"]
        if t["partition"] == "fit"
        for o in reg["graphs"][t["seed"]]
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        markers = list(pool.map(label_case, tasks))
    assert len(set(markers)) == 320
    receipt(markers, root / "labels-complete.json")


if __name__ == "__main__":
    main()
