"""P97 source-separated correction-amount probe and frozen localized-graph export."""

import argparse
import fcntl
import itertools
import traceback
from pathlib import Path

import numpy as np
import onnx
import torch

from data.causal_study import load_sources
from evaluation.head_export import NAMES, session_for
from evaluation.longform_review import aliases, history_files
from evaluation.reporting import sha256_file
from evaluation.trainability_audit import assert_reserved_isolation
from models.editable_change import calibrated_magnitude
from models.envelope_probe import probe_inputs
from models.fused_spectrum import BURN, prepare_fusion
from models.localized_fidelity import localized_bins
from models.restoration_head import predict_budget
from models.shared_support_probe import (
    DIM,
    GEOMETRY,
    RoutedModel,
    coordinates,
    eligibility,
    routed_db,
    solve,
)
from scripts.audit_fused_spectrum import snapshot
from scripts.audit_phase_routing import continued
from scripts.run_anchored_pilot import verify
from scripts.run_band_training import jsonl
from scripts.run_consistency_followup import read, registered
from scripts.run_localized_fidelity import feature_pair
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import batch_pool, clips_for, closure
from scripts.run_spectral_attribution import catalogs

ARMS = ("scalar", "geometry", "spectral", "clean_power")
REGION = slice(BURN, -1)


def prepare(root, prior):
    root.mkdir(parents=True, exist_ok=False)
    c = read(prior / "registration.json")
    repo = Path(c["repository"])
    checked_receipt(prior / "evidence-complete.json")
    verify(c["hashes"])
    inv = sorted(set(history_files(repo / "data")) | set((repo / "data/catalogs").glob("*.jsonl")))
    if (
        any(str(p) not in c["hashes"] for p in inv)
        or list(map(str, catalogs(repo))) != c["evaluation_catalogs"]
    ):
        raise ValueError("source reservation inventory drift")
    universe = {frozenset(aliases(r)): r for p in inv for r in jsonl(p)}
    rows, _ = load_sources(list(map(Path, c["manifests"])))
    sets = {s: {r["row_id"] for batch in bank for r in batch} for s, bank in c["schedules"].items()}
    assert_reserved_isolation(
        [rows[k] for k in set.union(*sets.values())],
        list(universe.values()),
        [r for p in catalogs(repo) for r in jsonl(p)],
    )
    seen = {
        s: closure({a for k in keys for a in aliases(rows[k])}, universe)
        for s, keys in sets.items()
    }
    slots = {}
    for seed, bank in c["schedules"].items():
        other = next(s for s in sets if s != seed)
        slots[seed] = {}
        for i, batch in enumerate(bank):
            for j, spec in enumerate(batch):
                row = rows[spec["row_id"]]
                slots[seed][f"{i:03d}-{j}"] = dict(
                    source=row["source_checksum"],
                    corpus=row["corpus"],
                    codec=row["codec_id"],
                    rate=row["sample_rate"],
                    view=row["channel_role"],
                    transfer=not bool(aliases(row) & seen[other]),
                )
    for p in c["probes"]:
        if p["other_unexposed"] != slots[p["seed"]][p["id"][4:]]["transfer"]:
            raise ValueError("historical connected-work split differs")
    snapshot(root)
    frozen = read(prior / "frozen.json")
    verify(frozen["hashes"])
    hashes = dict(c["hashes"])
    for seed in sets:
        checked_receipt(prior / f"features-{seed}.json")
        hashes.update(read(prior / f"features-{seed}.json")["files"])
        for o in c["origins"]:
            d = prior / "training" / seed / "hf_control" / o
            checked_receipt(d / "complete.json")
            hashes.update(read(d / "complete.json")["files"])
    files = [
        prior / "registration.json",
        prior / "frozen.json",
        prior / "complete.json",
        prior / "evidence-complete.json",
        *(root / "source").rglob("*"),
        repo / "docs/studies/localized-fidelity-p96.md",
    ]
    hashes.update({str(p): sha256_file(p) for p in files if p.is_file()})
    registered(
        dict(
            p96=str(prior),
            slots=slots,
            hashes=hashes,
            arms=ARMS,
            hypothesis="Under the P95 localized policy, current-hop input shape and level may specify how much of the frozen P96 hf_control magnitude correction to apply at positions eligible on both clean and compressed versions. Preserve original phase and all other native stages.",
            fit="Each of four frozen parent/schedule pairs uses its 640 original aligned slots and both roles. Minimize the sum of calibrated FFT256 signed magnitude residual errors squared on their shared support over hops 89 through penultimate. Roles have identical support. All slots have equal timeline; coherent amplitude-energy weighting of bins. Fit least squares once, no role label or clean counterpart at inference. Clamp gate to [0,1] after solving. Scalar optimum, geometry-only and 8-coordinate spectral slope ridge 1e-6 in RMS-standardized coordinates. Fourth control matches spectral gate clean correction power on fit by scalar attenuation. Keep both generator seeds.",
            coordinates="Intercept, normalized frequency, cutoff/Nyquist, rate/48000, local dB relative to frame RMS, bin contrast vs mean of immediate neighbors, frame level and >=8 kHz RMS level relative to full frame. Spectral terms in units of 20 dB. Geometry uses first four. Shared-support selection uses both roles only for fit/direct conditioning. Each native path uses only its own eligibility.",
            split="Fit using the complete own schedule. After freezing all coefficients/graphs, score all cross-schedule slots whose connected source/work aliases are absent from that fit schedule. Older generator training and earlier experiments can include these sources. Zero-support slots remain in population and are reported separately. Native review uses the original 80 first/last slots and 16 exposed stereo AAC rechecks.",
            gate="On every one of four source-separated transfer cells require lower paired direct shared-support RMS vs geometry and clean-power scalar, no higher clean RMS vs the clean-power scalar, and lower mean joint error power than the same gates swapped between roles at exactly matched bins. Include frozen parent, untouched grid and per-bin target-informed projection oracle; oracle never runs in deployment. Native cross paired magnitude must not rise, shape-change and attack must fall versus clean-power matched scalar; both clean HF magnitude and full PCM must not rise versus frozen hf_control localized. Require defined values on all sources for registered metrics; report recording bootstrap seed 71, 2000 draws. Cells and clips are dependent; no new unseen music or listening.",
            native="Freeze all 16 exports. Current state and phase preserved; verify one/two-channel ONNX parity, zero/unit endpoints, inactive and support boundaries. Render actual Rust localized path and raw mono OLA on the inherited case panel, reporting untreated, native identity, P96 frozen hf_control and hf_clean. Full-range PCM against original.",
        ),
        root / "registration.json",
    )
    receipt([root / "registration.json"], root / "prepared.json")


def load_parent(prior, c, seed, o):
    model, _ = continued(
        torch.load(c["starts"][seed][o]["path"], weights_only=False, map_location="cpu")
    )
    d = prior / "training" / seed / "hf_control" / o
    model.load_state_dict(
        torch.load(d / "endpoint.pth", weights_only=False, map_location="cpu")["model"]
    )
    return model.eval()


@torch.no_grad()
def grid(root, reg, c, seed, transfer):
    prior = Path(reg["p96"])
    src = next(s for s in c["schedules"] if s != seed) if transfer else seed
    bank = c["schedules"][src]
    clips = clips_for(root, c, src, "transfer" if transfer else "fit")
    models = {o: load_parent(prior, c, seed, o) for o in c["origins"]}
    files = []
    overlap = read(prior / f"support-overlap-{src}.json")["rows"]
    for offset in range(0, len(bank), 4):
        items = batch_pool(bank[offset : offset + 4], clips)
        xs = feature_pair(prior, Path(c["prior"]), c, src, offset, items)
        for i, ((obj, ctx), features) in enumerate(zip(items, xs, strict=True), offset):
            b = obj.batch
            ident = b["identity"].bool()
            torch.testing.assert_close(
                b["clean_wave"][ident], b["clean_wave"][~ident], rtol=0, atol=0
            )
            masks = localized_bins(prepare_fusion(b)["weights"], b["active"], b["rate"])[:, REGION]
            common = masks[~ident] & masks[ident]
            design = []
            delta = {o: [] for o in models}
            obs = []
            for selected, x in zip((~ident, ident), features, strict=True):
                view = {k: b[k][selected] for k in ("rate", "active", "cutoff")}
                view["x"] = x
                _, _, cond = probe_inputs(view, ctx[selected])
                if not torch.equal(eligibility(cond)[:, REGION], masks[selected]):
                    raise ValueError("exported support differs from native localized grid")
                db = x[:, 0, REGION]
                design.append(coordinates(db, cond[:, REGION]))
                observed = calibrated_magnitude(db)
                obs.append(observed)
                for o, model in models.items():
                    pred = predict_budget(model, view, ctx[selected])[0][:, 0, REGION]
                    delta[o].append(calibrated_magnitude(pred) - observed)
            for j, mask in enumerate(common):
                key = f"{i:03d}-{j}"
                if transfer and not reg["slots"][src][key]["transfer"]:
                    continue
                if int(mask.sum()) != overlap[i * 5 + j]["shared"]:
                    raise ValueError("shared positions disagree with P96 count")
                out = root / ("transfer-grid" if transfer else "fit-grid") / seed / (key + ".npz")
                out.parent.mkdir(exist_ok=True, parents=True)

                def pack(roles, j=j, mask=mask):
                    return np.stack([v[j][mask].numpy() for v in roles])

                with out.open("xb") as f:
                    np.savez(
                        f,
                        x=pack(design),
                        target=(obs[1][j] - obs[0][j])[mask].numpy(),
                        frames=len(mask),
                        **{o: pack(roles) for o, roles in delta.items()},
                    )
                files.append(out)
    receipt(files, root / (("transfer-grid-" if transfer else "fit-grid-") + seed + ".json"))
    return files


def fitted(files, origins):
    moments = {o: np.zeros((DIM, DIM)) for o in origins}
    targets = {o: np.zeros(DIM) for o in origins}
    for file in files:
        with np.load(file) as d:
            x = d["x"].astype(np.float64)
            for o in origins:
                v = x * d[o][..., None]
                w = v.reshape(-1, DIM)
                moments[o] += w.T @ w
                targets[o] += v[0].T @ d["target"]
    coefs = {
        o: {
            a: solve(moments[o], targets[o], n)
            for a, n in (("scalar", 1), ("geometry", GEOMETRY), ("spectral", DIM))
        }
        for o in origins
    }
    power = {o: np.zeros(2) for o in origins}
    for file in files:
        with np.load(file) as d:
            x = d["x"][1]
            for o in origins:
                residual = d[o][1]
                gate = np.clip(x @ coefs[o]["spectral"], 0, 1)
                power[o] += np.array([np.sum(residual**2), np.sum((gate * residual) ** 2)])
    for o in origins:
        full, routed = power[o]
        if full <= 0:
            raise ValueError("undefined fit clean-power control")
        coefs[o]["clean_power"] = np.zeros(DIM, np.float32)
        coefs[o]["clean_power"][0] = np.sqrt(routed / full)
    return {
        o: dict(
            coefs={a: v.tolist() for a, v in arms.items()},
            moments=moments[o].tolist(),
            target=targets[o].tolist(),
            power=power[o].tolist(),
        )
        for o, arms in coefs.items()
    }


def export(
    root,
    reg,
    c,
    seed,
    o,
    arm,
    coef,
    *,
    wrapper_cls=RoutedModel,
    transform=routed_db,
    study="p97-shared-support",
):
    prior = Path(reg["p96"])
    model = load_parent(prior, c, seed, o)
    wrapper = wrapper_cls(model, coef).eval()
    d = root / "graphs" / seed / arm / o
    d.mkdir(parents=True, exist_ok=False)
    path = d / "diagnostic.onnx"
    original = prior / "training" / seed / "hf_control" / o / "diagnostic.onnx"
    args = (
        torch.full((2, 2, 1, 129), -40.0),
        torch.ones(2, 1, 1538),
        torch.ones(2, 1, 3),
        model.initial_state(2),
    )
    torch.onnx.export(
        wrapper,
        args,
        str(path),
        input_names=list(NAMES[:4]),
        output_names=list(NAMES[4:]),
        dynamic_axes={n: {0: "channels"} for n in NAMES},
        opset_version=17,
        dynamo=False,
    )
    g = onnx.load(path)
    props = {v.key: v.value for v in onnx.load(original).metadata_props}
    onnx.helper.set_model_props(g, {**props, "soundex.study": study})
    onnx.checker.check_model(g, full_check=True)
    onnx.save(g, path)
    session = session_for(path)
    parent = session_for(original)
    rng = np.random.default_rng(97)

    peak = 0.0
    for channels, rate, active in itertools.product((1, 2), (44100, 48000), (0, 1)):
        x = rng.uniform(-95, 1, size=(channels, 2, 1, 129)).astype("f")
        x[:, 1] = rng.uniform(-np.pi, np.pi, size=x[:, 1].shape)
        cond = np.tile(np.float32([rate / 48000, 0.75, active]), (channels, 1, 1))
        feed = dict(
            features=x,
            condition=cond,
            context=rng.random((channels, 1, 1538), dtype=np.float32),
            state=model.initial_state(channels).numpy(),
        )
        pred, state = parent.run(None, feed)
        out, next_state = session.run(None, feed)
        wanted = transform(
            torch.from_numpy(x[:, 0]),
            torch.from_numpy(pred[:, 0]),
            torch.from_numpy(cond),
            wrapper.coefficients,
        ).numpy()
        np.testing.assert_array_equal(next_state, state)
        np.testing.assert_array_equal(out[:, 1], pred[:, 1])
        np.testing.assert_allclose(out[:, 0], wanted, atol=5e-5, rtol=1e-6)
        peak = max(peak, float(np.abs(out[:, 0] - wanted).max()))
    registered(
        dict(onnx=sha256_file(path), max_db_delta=peak, state_phase_exact=True), d / "export.json"
    )
    receipt([path, d / "export.json"], d / "complete.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "fit", "freeze", "transfer"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prior", type=Path)
    p.add_argument("--seed", choices=("851", "852"))
    a = p.parse_args()
    root = a.output.resolve()
    if a.mode == "prepare":
        return prepare(root, a.prior.resolve())
    if a.mode != "freeze" and not a.seed:
        p.error("schedule required")
    torch.set_num_threads(1)
    tag = a.mode + ("-" + a.seed if a.seed else "")
    with (root / (tag + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            reg = read(root / "registration.json")
            c = read(Path(reg["p96"]) / "registration.json")
            checked_receipt(root / "prepared.json")
            verify(reg["hashes"])
            if (
                Path(__file__).resolve().parents[1] != root / "source/training"
                or list(map(str, catalogs(Path(c["repository"])))) != c["evaluation_catalogs"]
            ):
                raise ValueError("registered snapshot or reservations changed")
            if a.mode == "fit":
                files = grid(root, reg, c, a.seed, False)
                result = fitted(files, c["origins"])
                registered(result, root / f"fit-{a.seed}.json")
                for o, row in result.items():
                    for arm, coef in row["coefs"].items():
                        export(root, reg, c, a.seed, o, arm, coef)
                return
            if a.mode == "freeze":
                files = [root / "prepared.json"]
                for s in c["schedules"]:
                    checked_receipt(root / f"fit-grid-{s}.json")
                    files.extend([root / f"fit-{s}.json", root / f"fit-grid-{s}.json"])
                    for o, arm in itertools.product(c["origins"], ARMS):
                        marker = root / "graphs" / s / arm / o / "complete.json"
                        checked_receipt(marker)
                        files.append(marker)
                return receipt(files, root / "frozen.json")
            checked_receipt(root / "frozen.json")
            grid(root, reg, c, a.seed, True)
        except BaseException:
            registered(dict(traceback=traceback.format_exc()), root / (tag + "-failure.json"))
            raise


if __name__ == "__main__":
    main()
