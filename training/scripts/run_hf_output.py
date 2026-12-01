"""P94 matched absolute magnitude and shape movement after the deployment proxy."""

import argparse
import fcntl
import math
import traceback
from functools import partial
from pathlib import Path
from statistics import mean, median

import torch

from evaluation.longform_review import history_files
from evaluation.native_shape_inputs import paired_features
from evaluation.reporting import sha256_file
from evaluation.spectral_training import adam_update
from models.fused_spectrum import phase_objective
from models.hf_output_objective import hf_output_risks
from models.hf_window_objective import window_level_risk
from models.raw_hf_shape import hf_shape_risk
from models.restoration_head import predict_budget
from scripts.audit_fused_spectrum import snapshot
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_editable_change import REPLAY, freeze
from scripts.run_fused_level_change import load_arm, placed_waves
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_raw_hf_shape import WEIGHT, batch_pool, clips_for
from scripts.run_spectral_attribution import catalogs
from scripts.run_temporal_hf_shape import train
from scripts.run_window_factorial import update as window_update

TERMS = {
    REPLAY: (),
    "output_magnitude": ("magnitude",),
    "output_movement": ("movement",),
    "output_joint": ("magnitude", "movement"),
}
PRIMARY = "output_joint"


def prepare(root, prior, evidence):
    reg = root / "registration.json"
    paths = [
        prior / f"{n}.json"
        for n in ("registration", "complete", "freeze-complete", "renders", "inputs")
    ]
    paths += [evidence / "complete.json", evidence / "target-population.json"]
    if reg.is_file():
        existing = read(reg)
        if (existing["p93"], existing["p93_evidence"]) != (str(prior), str(evidence)):
            raise ValueError("existing study has different inputs")
        verify(existing["hashes"])
        receipt([reg, *paths], root / "prepared.json")
        return
    for p in (
        prior / "complete.json",
        prior / "freeze-complete.json",
        prior / "renders.json",
        prior / "inputs.json",
        evidence / "complete.json",
    ):
        checked_receipt(p)
    c = read(prior / "registration.json")
    repo = Path(c["repository"])
    if list(map(str, catalogs(repo))) != c["evaluation_catalogs"] or any(
        str(p) not in c["hashes"]
        for p in set(history_files(repo / "data")) | set((repo / "data/catalogs").glob("*.jsonl"))
    ):
        raise ValueError("reserved catalogs or connected-work inventory changed")
    verify(c["hashes"])
    frozen = read(prior / "frozen.json")
    snapshot(root)
    hashes = {
        **c["hashes"],
        **frozen["hashes"],
        **read(prior / "renders.json")["files"],
        **{
            str(p): sha256_file(p)
            for p in [*paths, prior / "frozen.json", *(root / "source").rglob("*")]
            if p.is_file()
        },
    }
    config = {
        **c,
        "version": "soundex-p94-output-magnitude-movement-v1",
        "p93": str(prior),
        "p93_evidence": str(evidence),
        "controls": frozen["models"],
        "hashes": hashes,
        "arms": list(TERMS),
        "primary": PRIMARY,
        "hypothesis": "The P92 envelope-change objective and P93 signed editable-bin change leave a magnitude/temporal tradeoff. Add the absolute original-reference >=8 kHz magnitude RMS and multiresolution within-band shape movement RMS directly on final-PCM analysis at FFT 512, 2048, and 8192. Cross the addition of both terms while retaining the full P92 objective in all arms.",
        "scale_rule": "For each schedule match each term's median frozen-parent four-batch gradient norm to the weighted P92 envelope norm over the same 64 schedule groups. The single and joint arm use the same coefficient for each term. A joint arm can change total gradient strength. Report actual Adam displacement and registered single-term and interaction effects.",
        "budget": "16 trajectories by 32 updates with inherited moments, identical source schedule, starting parameters, and fixed deployment proxy. Freeze all exports. Compare all four P92 replays exactly.",
        "gate": "In eight paired normal Rust TRAIN cells, joint must have no higher HF magnitude RMS and lower shape-change power and attack RMS than the exact P92 long_absolute control. Require all sources defined. Factor contrasts versus magnitude-only and movement-only are reported separately. Use recording means and fixed seed-71 2000-draw bootstrap. No threshold or checkpoint tuning.",
        "review": "Reuse all previous controls, 80 paired TRAIN views and corresponding clean views, and 16 exposed stereo AAC works. Check raw/native output, two term correspondence, and measured treatment power relative to aligned untreated audio. Original lossless references and reservations stay fixed.",
    }
    registered(config, reg)
    receipt([reg, *paths], root / "prepared.json")


def calibrate(root, c, seed):
    old_path = Path(c["p93_evidence"]) / "target-population.json"
    old = read(old_path)
    bank = c["schedules"][seed]
    clips = clips_for(root, c, seed, "train")
    models = {origin: load_arm(root, c, seed, origin, "parent") for origin in c["origins"]}
    groups = {}
    for offset in range(0, len(bank), 4):
        batches = batch_pool(bank[offset : offset + 4], clips)
        features = paired_features(Path(c["prior"]), c, seed, offset, batches)
        for origin, model in models.items():
            params = list(model.parameters())
            gradients = {}
            for (obj, ctx), x in zip(batches, features, strict=True):
                _, final, ref, rates = placed_waves(model, obj.batch, ctx, x)
                for term, risk in zip(
                    ("magnitude", "movement"), hf_output_risks(final, ref, rates), strict=True
                ):
                    pieces = torch.autograd.grad(
                        risk.mean() / len(batches),
                        params,
                        allow_unused=True,
                        retain_graph=term == "magnitude",
                    )
                    vector = torch.cat(
                        [
                            (p.new_zeros(p.numel()) if g is None else g.flatten()).double()
                            for p, g in zip(params, pieces, strict=True)
                        ]
                    )
                    gradients[term] = gradients.get(term, 0) + vector
            key = f"{seed}/{origin}/{offset}"
            norms = {k: float(v.norm()) for k, v in gradients.items()}
            reference = old[key]["norms"]
            if not math.isclose(norms["movement"], reference["shape"], rel_tol=5e-6):
                raise ValueError("P93 movement derivative mismatch")
            norms[REPLAY] = reference[REPLAY]
            if not all(math.isfinite(v) and v > 0 for v in norms.values()):
                raise ValueError("undefined gradient scale")
            cosine = (
                float(gradients["magnitude"] @ gradients["movement"])
                / norms["magnitude"]
                / norms["movement"]
            )
            groups[key] = dict(norms=norms, cosine=cosine)
        if (offset + 4) % 32 == 0:
            print(seed, "calibrated groups per parent", (offset + 4) // 4, flush=True)
    if len(groups) != 64:
        raise ValueError("incomplete gradient population")
    medians = {
        k: median(r["norms"][k] for r in groups.values()) for k in ("magnitude", "movement", REPLAY)
    }
    base = c["calibration"][seed]["weights"][REPLAY] * medians[REPLAY]
    scales = {k: base / medians[k] for k in ("magnitude", "movement")}
    path = root / f"scales-{seed}.json"
    registered(dict(groups=groups, medians=medians, weights=scales), path)
    receipt([root / "prepared.json", old_path, path], root / f"calibrated-{seed}.json")


def update(model, optimizer, arm, batches, features, *, base, scales):
    if arm == REPLAY:
        return window_update(model, optimizer, arm, batches, features, weights={REPLAY: base})

    values = []

    def backward():
        for (obj, ctx), x in zip(batches, features, strict=True):
            b = obj.batch
            common = phase_objective(predict_budget(model, b, ctx)[0], b, include_fused=True)
            raw, final, ref, rates = placed_waves(model, b, ctx, x)
            static = hf_shape_risk(raw, ref, rates).mean()
            envelope = window_level_risk(final, ref, rates, REPLAY).mean()
            magnitude, movement = (r.mean() for r in hf_output_risks(final, ref, rates))
            aux = {"magnitude": magnitude, "movement": movement}
            risk = (
                common
                + 0.5 * WEIGHT * static
                + base * envelope
                + sum(scales[k] * aux[k] for k in TERMS[arm])
            )
            (risk / len(batches)).backward()
            values.append(
                [float(v.detach()) for v in (common, static, envelope, magnitude, movement, risk)]
            )
        return mean(row[-1] for row in values)

    step = adam_update(model.parameters(), optimizer, backward)
    return {
        **step,
        **dict(
            zip(
                ("common", "static", "level", "magnitude", "movement", "risk"),
                map(mean, zip(*values, strict=True)),
                strict=True,
            )
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=("prepare", "calibrate", "preflight", "train", "freeze", "review")
    )
    for k in ("output", "prior", "evidence"):
        p.add_argument("--" + k, type=Path, required=k == "output")
    p.add_argument("--seed", choices=("851", "852"))
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    if a.mode == "prepare" and not (a.prior and a.evidence):
        p.error("prepare requires --prior and --evidence")
    if a.mode in ("calibrate", "train") and not a.seed:
        p.error("schedule required")
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    tag = a.mode + ("-" + a.seed if a.seed else "")
    with (root / (tag + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if a.mode == "prepare":
                return prepare(root, a.prior.resolve(), a.evidence.resolve())
            checked_receipt(root / "prepared.json")
            c = read(root / "registration.json")
            verify(c["hashes"])
            if list(map(str, catalogs(Path(c["repository"])))) != c["evaluation_catalogs"]:
                raise ValueError("reservation drift")
            if Path(__file__).resolve().parents[1] != root / "source/training":
                raise ValueError("use the registered source snapshot")
            if a.mode == "calibrate":
                return calibrate(root, c, a.seed)
            from scripts.review_hf_output import correspondence, review

            if a.mode == "preflight":
                return correspondence(root, c, before=True)
            checked_receipt(root / "preflight-complete.json")
            if a.mode == "train":
                for seed in c["schedules"]:
                    checked_receipt(root / f"calibrated-{seed}.json")
                return train(
                    root,
                    c,
                    a.seed,
                    arms=TERMS,
                    updater=partial(
                        update,
                        base=c["calibration"][a.seed]["weights"][REPLAY],
                        scales=read(root / f"scales-{a.seed}.json")["weights"],
                    ),
                )
            if a.mode == "freeze":
                return freeze(root, c)
            review(root, c, a.workers)
        except BaseException:
            registered(dict(traceback=traceback.format_exc()), root / (tag + "-failure.json"))
            raise


if __name__ == "__main__":
    main()
