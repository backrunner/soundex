"""P95 replay of crossover contribution swaps and a native fusion control."""

import argparse
import fcntl
import itertools
import subprocess
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from evaluation.adapter_runtime import environment
from evaluation.crossover_attribution import (
    STAGES,
    component_arms,
    interference_power,
    ola,
    split_trace,
)
from evaluation.hf_level_change import change_components
from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from evaluation.restoration_panel import panel
from evaluation.rust_bridge import read_sxa
from models.fused_spectrum import BURN
from scripts.audit_fused_spectrum import snapshot
from scripts.review_editable_change import eligible
from scripts.review_endpoint_transport import positive_flux
from scripts.review_hf_level_change import START, scores
from scripts.review_window_factorial import COHORTS, factor_effects
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_spectral_attribution import catalogs

CONTROL = "long_absolute"
CANDIDATE = "output_joint"
METRICS = ("hf_magnitude_error_rms", "shape_change_power", "hf_attack_error_rms")
SWAPS = ("10-vs-00", "11-vs-01", "01-vs-00", "11-vs-10")
MAX_PEAK, MAX_RMS = 2**-14, 2e-5


def prepare(root, prior, evidence):
    reg = root / "registration.json"
    if reg.exists():
        previous = read(reg)
        if (previous["p94"], previous["evidence"]) != (str(prior), str(evidence)):
            raise ValueError("prior registration differs")
        verify(previous["hashes"])
        return
    for p in (
        prior / "complete.json",
        prior / "inputs.json",
        prior / "freeze-complete.json",
        prior / "renders.json",
        evidence / "complete.json",
        evidence / "stages/complete.json",
    ):
        checked_receipt(p)
    original = read(prior / "registration.json")
    verification = [
        prior / "registration.json",
        prior / "complete.json",
        prior / "inputs.json",
        prior / "renders.json",
        prior / "frozen.json",
        evidence / "complete.json",
        evidence / "stages/complete.json",
        evidence / "stages/stage-comparisons.json",
    ]
    snapshot(root)
    paths = [*verification, *(p for p in (root / "source").rglob("*") if p.is_file())]
    old = read(prior / "frozen.json")
    hashes = {
        **original["hashes"],
        **old["hashes"],
        **read(prior / "inputs.json")["files"],
        **read(prior / "renders.json")["files"],
        **{str(p): sha256_file(p) for p in paths},
    }
    verify(hashes)
    if list(map(str, catalogs(Path(original["repository"])))) != original["evaluation_catalogs"]:
        raise ValueError("reserved catalog inventory differs")
    cfg = {
        **original,
        "p94": str(prior),
        "evidence": str(evidence),
        "hashes": hashes,
        "models": {
            path: graph
            for path, graph in old["models"].items()
            if any(f"/{arm}/" in path for arm in (CANDIDATE, CONTROL))
        },
        "study": "soundex-p95-crossover-attribution-v1",
        "budget": "Zero optimizer updates. All previously registered paired and clean mono TRAIN roles and 16 exposed stereo AAC works. Two frozen models at each seed and origin. No additional sources.",
        "hypothesis": "The raw temporal gain lost at magnitude fusion arises when replacement of the retained-side magnitude changes the combined synthesis response. Measure retained and model-side contributions and their nonlinear interaction at activity-selected and magnitude crossover stages. At magnitude fusion both carriers use pre-phase-fusion activity phase. Reuse native phase-only as a full-path causal control with phase fusion and safety path in place.",
        "shadow": "Use actual native effective weights. Before magnitude crossover split activity into complementary shares; after it the first branch carries observed magnitudes, and the other carries weighted model magnitudes plus native rounding remainder. Propagate through complete FP64 OLA. Anchor exact Rust endpoints and split finite closure evenly; score alternate remainder assignments as a numerical sensitivity check. Inspect physical HF model-delta cross power independently. Inference predictions remain fixed per model.",
        "review": "Compare source means and 2000 seed-71 intervals. Preserve counterexamples, invalid diagnostics and undefined scores. Compare current versus phase-only for both frozen models and paired interaction. Descriptive bypass screen on P94 only requires paired magnitude RMS no higher and shape power and attack RMS lower in each cell, plus clean magnitude and full PCM error no higher in every clean cell. No release, new candidate selection or retraining follows this mechanism diagnostic.",
    }
    if len(cfg["models"]) != 8:
        raise ValueError("requires a complete 2 by 2 panel of frozen model pairs")
    registered(cfg, reg)


def replay(binary, graph, source, policy, mode):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        subprocess.run(
            [
                binary,
                graph,
                str(source),
                str(d / "out.sxa"),
                str(d / "meta.json"),
                "1",
                *([mode] if mode else []),
            ],
            env={**environment(), "SOUNDEX_DIAGNOSTIC_FUSION": policy},
            check=True,
            capture_output=True,
            text=True,
        )
        wave, rate = read_sxa(d / "out.sxa")
        report = read(d / "meta.json")
    if (
        report["sample_rate"] != rate
        or report["channels"] != wave.shape[1]
        or not report["finite"]
        or report["dsp_delay_samples"] != 128
        or report["condition_ablation"] != "native"
        or report["fusion_ablation"] != policy
        or report["lookahead_samples"] != 0
        or not np.isfinite(wave).all()
    ):
        raise ValueError("unexpected Rust path or timeline")
    return wave, report


def shadow_scores(wave, target, rate):
    vals = panel(wave, target, rate)["metrics"]
    delta = positive_flux(wave, rate) - positive_flux(target, rate)
    shape = change_components(wave, target, rate)[0]["shape_change_power"]
    return {
        "hf_magnitude_error_rms": vals["hf_magnitude_error_rms"],
        "shape_change_power": shape,
        "hf_attack_error_rms": float(np.sqrt(np.mean(np.square(delta).sum(-1)))),
        "hf_dynamics_error_rms": vals["hf_dynamics_error_rms"],
        "hf_shape": vals["hf_shape"],
    }


def discrepancy(a):
    return dict(peak=float(np.max(np.abs(a))), rms=float(np.sqrt(np.mean(a**2))))


def point(stage, base, joint, br, jr, target, rate):
    old, new = (ola(b) for b in (br, jr))
    closure0 = discrepancy((old.sum(-1, keepdims=True) - base)[START:-128])
    closure1 = discrepancy((new.sum(-1, keepdims=True) - joint)[START:-128])
    r, g = (new - old)[START:-128].T
    base = base[START:-128].astype(float)
    joint = joint[START:-128].astype(float)
    r, g = r[:, None], g[:, None]
    arms, error = component_arms(base, joint, r, g)
    bounds = [closure0, closure1, discrepancy(error)]
    if any(q["peak"] > MAX_PEAK or q["rms"] > MAX_RMS for q in bounds):
        raise ValueError(f"Rust reconstruction disagrees at {stage}: {bounds}")
    metrics = {k: shadow_scores(v, target, rate) for k, v in arms.items()}
    sensitivity = {}
    for k in ("10", "01"):
        v = arms[k]
        outside = [shadow_scores(v + s * 0.5 * error, target, rate) for s in (-1, 1)]
        sensitivity[k] = {
            m: [min(a[m] for a in outside), max(a[m] for a in outside)] for m in METRICS
        }
    return dict(
        stage=stage,
        scores=metrics,
        roundoff=sensitivity,
        coherent=interference_power(r, g, rate),
        bounds=bounds,
    )


def support_summary(old, new, weights, active, rate):
    high = np.arange(129) * rate >= 8000 * 256
    weights = weights[:, high]
    change = (new - old)[:, high]
    # A native analysis frame uses calibrated one-sided RMS units.
    sides = np.full(129, 2.0)
    sides[0] = sides[-1] = 1
    power = np.abs(change) ** 2 * sides[high] / (256 * 96)
    masks = {
        "retained": weights == 0,
        "blend": (weights > 0) & (weights < 1),
        "generated": weights == 1,
    }
    return {
        k: dict(bins=int(m.sum()), power=float(np.mean(np.sum(m * power, axis=1))))
        for k, m in masks.items()
    } | {"active_hops": int(active.sum())}


def run_case(task):
    root, c, role, case = task
    torch.set_num_threads(1)
    prior = Path(c["p94"])
    case_id = case["id"] + "-" + role
    dest = root / "cases" / case_id
    marker = dest / "complete.json"
    if marker.is_file():
        checked_receipt(marker)
        return marker
    if role == "aac":
        source, target = map(Path, (case["input"], case["ref"]))
    else:
        inputs = prior / "inputs" / case["id"]
        source, target = inputs / (role + ".sxa"), inputs / "clean.sxa"
    dry, rate = read_sxa(source)
    clean, sr = read_sxa(target)
    if rate != sr or rate != case["rate"] or dry.shape != clean.shape:
        raise ValueError("unaligned original and compressed audio")
    count = 10 * rate if role == "aac" else len(dry) - START - 128
    reference = clean[START - 128 : START - 128 + count]
    untreated = dry[START - 128 : START - 128 + count]
    segment = slice(START, START + count)
    records = []
    staged = []
    for seed, origin in itertools.product(c["schedules"], c["origins"]):
        if role != "aac" and seed != case["seed"] and not case["other_unexposed"]:
            continue
        traces = {}
        for arm in (CONTROL, CANDIDATE):
            label = f"{seed}/{arm}/{origin}"
            base = Path(c["p92"]) if arm == CONTROL else prior
            folder = base / "renders" / case_id
            checked_receipt(folder / "complete.json")
            stored = folder / label
            if role == "aac":
                current, rr = read_sxa(stored / "output.sxa")
                if rr != rate:
                    raise ValueError("frozen stereo rate changed")
            else:
                with np.load(stored / "audio.npz") as z:
                    current = z["normal"]
                    raw = z["raw"]
            model = c["models"][label]
            mode = None if role == "aac" else "trace"
            if role != "aac":
                repeated, actual = replay(
                    c["binary"], model, source, "current", "stages" if role == "paired" else mode
                )
                np.testing.assert_array_equal(current, repeated)
            ablated, diagnostic = replay(c["binary"], model, source, "phase-only", mode)
            if ablated.shape != current.shape or ablated.shape != dry.shape:
                raise ValueError("policy changed delay or trace extent")
            if role != "aac":
                for k in ("features", "condition", "prediction"):
                    if [x[k] for x in actual["traces"]] != [x[k] for x in diagnostic["traces"]]:
                        raise ValueError(f"policy changed frozen {k}")
            if role == "paired":
                lanes = actual["traces"]
                np.testing.assert_array_equal(
                    np.asarray([t["dsp"][0]["raw_ola"] for t in lanes], np.float32).reshape(-1, 1),
                    raw,
                )
                stages = {
                    k: np.asarray([t["dsp"][0][k] for t in lanes], np.float32).reshape(-1, 1)
                    for k in STAGES
                }
                parts, remainder, weights, active = split_trace(actual)
                rem = discrepancy(ola([remainder])[START:-128])
                if rem["peak"] > MAX_PEAK or rem["rms"] > MAX_RMS:
                    raise ValueError(f"nominal crossfade differs from measured trace: {rem}")
                traces[arm] = (stages, parts, weights, active, rem)
            reference_scores = next(
                r["scores"]
                for r in read(folder / "scores.json")
                if r["path"] == label and r["stage"] == "native"
            )
            for policy, pcm in (("current", current), ("phase-only", ablated)):
                wave = pcm[segment]
                vals, _ = scores(wave, reference, rate)
                if policy == "current" and vals != reference_scores:
                    raise ValueError("frozen case scores changed on replay")
                vals["intervention_hf_power"] = interference_power(
                    wave.astype(float) - untreated, np.zeros_like(wave), rate
                )["summed_hf_power"]
                records.append(
                    dict(case=case_id, source=case["source"], path=f"{label}/{policy}", scores=vals)
                )
        if role == "paired":
            c_stage, c_parts, w, a, cr = traces[CONTROL]
            j_stage, j_parts, ww, aa, jr = traces[CANDIDATE]
            np.testing.assert_array_equal(w, ww)
            np.testing.assert_array_equal(a, aa)
            stages = [
                point(k, c_stage[k], j_stage[k], c_parts[k], j_parts[k], reference, rate)
                for k in STAGES
            ]
            support = support_summary(
                sum(c_parts[STAGES[0]])[BURN:-1],
                sum(j_parts[STAGES[0]])[BURN:-1],
                w[BURN:-1],
                a[BURN:-1],
                rate,
            )
            staged.append(
                dict(
                    case=case_id,
                    source=case["source"],
                    seed=seed,
                    origin=origin,
                    cohort="own" if seed == case["seed"] else "cross",
                    support=support,
                    nominal_closure=[cr, jr],
                    stages=stages,
                )
            )
    values = dest / "case.json"
    registered(dict(native=records, shadow=staged), values)
    receipt([values], marker)
    return marker


def comparison(rows, name, edges):
    results = {}
    for key in edges:
        a, b = key.split("-vs-")
        results[key] = strict_paired_recordings(rows, name(a), name(b))
    return results


def shadow_results(root, c, shadow):
    transitions = []
    summary = {}
    prior = read(Path(c["evidence"]) / "stages/stage-comparisons.json")
    for seed, origin, cohort in itertools.product(c["schedules"], c["origins"], ("own", "cross")):
        name = f"{seed}/{origin}/{cohort}"
        block = [
            r for r in shadow if (r["seed"], r["origin"], r["cohort"]) == (seed, origin, cohort)
        ]
        cell = {}
        for tag in STAGES:
            rows = []
            for r in block:
                stage = next(x for x in r["stages"] if x["stage"] == tag)
                rows.extend(
                    dict(case=r["case"], source=r["source"], path=k, scores=v)
                    for k, v in stage["scores"].items()
                )
            pairs = comparison(rows, str, (*SWAPS, "11-vs-00"))
            for m in METRICS:
                a = pairs["11-vs-00"][m]
                b = prior[name][tag][m]
                np.testing.assert_allclose(
                    [a["mean_delta"], *a["paired_source_bootstrap_95"]],
                    [b["mean_delta"], *b["paired_source_bootstrap_95"]],
                    rtol=1e-9,
                    atol=1e-17,
                )
            effects = factor_effects(pairs, edges=SWAPS, names=("retained", "model"))
            cell[tag] = dict(pairs=pairs, effects=effects)
        for r in block:
            first, second = r["stages"]
            for m in METRICS:

                def terms(stage, metric=m):
                    z = {k: row[metric] for k, row in stage["scores"].items()}
                    return dict(
                        retained=z["10"] - z["00"],
                        model=z["01"] - z["00"],
                        interaction=(z["11"] - z["01"]) - (z["10"] - z["00"]),
                        total=z["11"] - z["00"],
                    )

                a, b = terms(first), terms(second)
                # Retained-only and model-only are evaluated relative to frozen P92.
                # The interaction is the remaining exact nonlinear response.
                transitions.append(
                    dict(
                        cell=name,
                        case=r["case"],
                        source=r["source"],
                        metric=m,
                        delta={k: b[k] - a[k] for k in a},
                    )
                )
        table = {}
        for m in METRICS:
            delta = [v for v in transitions if v["cell"] == name and v["metric"] == m]
            pts = []
            for row in delta:
                vals = row["delta"]
                if not np.isclose(
                    sum(vals[k] for k in ("retained", "model", "interaction")),
                    vals["total"],
                    rtol=1e-10,
                    atol=1e-17,
                ):
                    raise ValueError("inconsistent factorial transition")
                pts.append(
                    dict(source=row["source"], case=row["case"], path="transition", scores=vals)
                )
                pts.append(
                    dict(
                        source=row["source"],
                        case=row["case"],
                        path="zero",
                        scores=dict.fromkeys(vals, 0.0),
                    )
                )
            table[m] = strict_paired_recordings(pts, "transition", "zero")
        cell["transitions"] = table
        summary[name] = cell
    registered(transitions, root / "shadow-transitions.json")
    registered(summary, root / "shadow-summary.json")


def assess(root, c, markers):
    data = [read(p.parent / "case.json") for p in markers]
    native = [r for case in data for r in case["native"]]
    shadow = [r for case in data for r in case["shadow"]]
    if len(shadow) != 250 or len(native) != 2256:
        raise ValueError("incomplete policy or attribution geometry")
    shadow_results(root, c, shadow)
    cases = {
        r["id"] + "-" + role: r
        for role, group in (("paired", c["probes"]), ("clean", c["probes"]), ("aac", c["aac"]))
        for r in group
    }
    native_cells = {}
    decisions = []
    edges = (
        "p94_bypass-vs-p94_current",
        "p92_bypass-vs-p92_current",
        "p94_current-vs-p92_current",
        "p94_bypass-vs-p92_bypass",
    )
    for seed, origin, (cohort, role) in itertools.product(c["schedules"], c["origins"], COHORTS):
        arms = {
            f"{short}_{mode}": f"{seed}/{model}/{origin}/{policy}"
            for short, model in (("p92", CONTROL), ("p94", CANDIDATE))
            for mode, policy in (("current", "current"), ("bypass", "phase-only"))
        }
        block = [
            r
            for r in native
            if eligible(r, cases, seed, cohort, role) and r["path"] in arms.values()
        ]
        count = len({r["source"] for r in block})
        pairs = comparison(block, arms.__getitem__, edges)
        fx = factor_effects(
            pairs, edges=(edges[1], edges[0], edges[2], edges[3]), names=("bypass", "p94")
        )
        path = f"{seed}/{origin}/{cohort}/{role}"
        native_cells[path] = dict(pairs=pairs, factor=fx)
        if role == "aac":
            continue
        checks = {}
        metrics = METRICS if role == "paired" else (METRICS[0], "full_pcm_error_rms")
        for i, key in enumerate(metrics):
            row = pairs[edges[0]][key]
            checks[key] = bool(
                row["sources"] == count
                and not row["undefined_sources"]
                and (row["mean_delta"] < 0 if role == "paired" and i else row["mean_delta"] <= 0)
            )
        decisions.append(dict(cell=path, sources=count, checks=checks))
    registered(native_cells, root / "native-summary.json")
    registered(
        dict(
            bypass_qualified_for_followup=all(all(r["checks"].values()) for r in decisions),
            cells=decisions,
        ),
        root / "decision.json",
    )
    products = [
        root / (name + ".json")
        for name in (
            "registration",
            "cases",
            "shadow-transitions",
            "shadow-summary",
            "native-summary",
            "decision",
        )
    ]
    receipt(products, root / "complete.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "preflight", "run"))
    for k in ("output", "prior", "evidence"):
        p.add_argument("--" + k, type=Path, required=k == "output")
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    if a.mode == "prepare" and not (a.prior and a.evidence):
        p.error("prepare requires --prior and --evidence")
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if a.mode == "prepare":
                return prepare(root, a.prior.resolve(), a.evidence.resolve())
            c = read(root / "registration.json")
            verify(c["hashes"])
            if Path(__file__).resolve().parents[1] != root / "source/training":
                raise ValueError("use the sealed source snapshot")
            if list(map(str, catalogs(Path(c["repository"])))) != c["evaluation_catalogs"]:
                raise ValueError("evaluation reservations differ")
            if a.mode == "preflight":
                samples = [
                    ("paired", c["probes"][0]),
                    ("clean", c["probes"][0]),
                    ("aac", c["aac"][0]),
                ]
                files = [run_case((root, c, role, row)) for role, row in samples]
                receipt(files, root / "preflight.json")
                return
            checked_receipt(root / "preflight.json")
            tasks = [
                (root, c, role, row)
                for role, rows in (
                    ("paired", c["probes"]),
                    ("clean", c["probes"]),
                    ("aac", c["aac"]),
                )
                for row in rows
            ]
            markers = []
            with ProcessPoolExecutor(a.workers) as pool:
                for i, file in enumerate(pool.map(run_case, tasks), 1):
                    markers.append(file)
                    if i % 32 == 0:
                        print("completed", i, "cases", flush=True)
            receipt(markers, root / "cases.json")
            assess(root, c, markers)
        except BaseException:
            registered(dict(traceback=traceback.format_exc()), root / (a.mode + "-failure.json"))
            raise


if __name__ == "__main__":
    main()
