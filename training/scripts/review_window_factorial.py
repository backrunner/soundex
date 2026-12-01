"""P92 recording-paired simple effects, factorial interaction and frozen native gate."""

import itertools
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import strict_paired_recordings
from models.hf_window_objective import ARMS
from scripts.review_hf_level_change import SCREEN, render
from scripts.run_anchored_pilot import verify
from scripts.run_consistency_followup import read, registered
from scripts.run_longform_review import checked_receipt, receipt
from scripts.run_window_factorial import correspondence

GATE = (*SCREEN, "hf_attack_error_rms")
COHORTS = (
    ("own", "paired"),
    ("cross", "paired"),
    ("own", "clean"),
    ("cross", "clean"),
    ("recheck", "aac"),
)


def factor_effects(
    pairs,
    *,
    edges=(
        "long_normalized-vs-fused",
        "long_absolute-vs-short_absolute",
        "short_absolute-vs-fused",
        "long_absolute-vs-long_normalized",
    ),
    names=("long_minus_short", "absolute_minus_normalized"),
):
    """Average the parallel simple effects and pair the interaction by recording."""
    first, second = names
    result = {}
    for key in pairs[edges[0]]:
        vals = [pairs[e][key] for e in edges]
        groups = [v.get("source_deltas", {}) for v in vals]
        missing = sorted(set().union(*(v["undefined_sources"] for v in vals)))
        populations = [
            set(z) | set(v["undefined_sources"]) for z, v in zip(groups, vals, strict=True)
        ]
        if any(g != populations[0] for g in populations[1:]):
            raise ValueError("unpaired factorial population")
        names = sorted(populations[0] - set(missing))
        result[key] = {}
        if names:
            a, b, c, d = np.asarray([[g[n] for n in names] for g in groups])
            idx = np.random.default_rng(71).integers(len(names), size=(2000, len(names)))
            contrasts = {
                first: (a + b) / 2,
                second: (c + d) / 2,
                "interaction": b - a,
            }
        else:
            contrasts = {k: [] for k in (first, second, "interaction")}
        for k, x in contrasts.items():
            row = dict(sources=len(names), undefined_sources=missing)
            if names:
                row.update(
                    mean_delta=float(np.mean(x)),
                    paired_source_bootstrap_95=np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist(),
                    source_deltas=dict(zip(names, map(float, x), strict=True)),
                )
            result[key][k] = row
    return result


def cases_with_controls(root, c, *, additional=()):
    cases = {r["id"] + "-" + role: r for r in c["probes"] for role in ("paired", "clean")}
    cases.update({r["id"] + "-aac": r for r in c["aac"]})
    rows = []
    for case in cases:
        seen = set()
        dry = None
        for base in (root, *additional, Path(c["p91"]), Path(c["p90"])):
            folder = base / "renders" / case
            checked_receipt(folder / "complete.json")
            part = read(folder / "scores.json")
            untreated = [r for r in part if r["path"] == "untreated"]
            if len(untreated) != 1 or (dry is not None and untreated != dry):
                raise ValueError("untreated or schema drift")
            for r in part:
                key = (r["path"], r["stage"])
                if r["case"] != case or r["source"] != cases[case]["source"]:
                    raise ValueError("source mismatch")
                if key in seen:
                    if key == ("untreated", "native"):
                        continue
                    raise ValueError("duplicate control")
                seen.add(key)
                rows.append(r)
            dry = untreated
    return cases, rows


def assess(root, c):
    cases, rows = cases_with_controls(root, c)
    markers = []
    screen = []
    counts = {}
    for seed, origin in itertools.product(c["schedules"], c["origins"]):
        for cohort, role in COHORTS:
            selected = [
                r
                for r in rows
                if r["case"].endswith("-" + role)
                and (
                    cohort == "recheck"
                    or (
                        cases[r["case"]]["seed"] == seed
                        if cohort == "own"
                        else cases[r["case"]]["seed"] != seed
                        and cases[r["case"]]["other_unexposed"]
                    )
                )
            ]
            count = len({r["source"] for r in selected})
            counts[f"{seed}/{cohort}/{role}"] = count
            for stage in ("native",) if role == "aac" else ("raw", "native"):
                usable = [r for r in selected if r["stage"] == stage]
                baselines = ["shape", "fused", "level", "control", "parent"]
                if stage == "native":
                    baselines += ["legacy", "untreated", "identity_dsp"]
                contrasts = [(a, b) for a in ARMS for b in baselines if a != b]
                contrasts.extend(
                    [("long_absolute", "short_absolute"), ("long_absolute", "long_normalized")]
                )

                def label(a, seed=seed, origin=origin):
                    if a == "parent":
                        return origin
                    if a in ("legacy", "identity_dsp", "untreated"):
                        return a
                    return f"{seed}/{a}/{origin}"

                pairs = {
                    a + "-vs-" + b: strict_paired_recordings(usable, label(a), label(b))
                    for a, b in contrasts
                }
                d = root / "assessment" / seed / origin / cohort / role
                pair_path = d / (stage + ".json")
                fx_path = d / (stage + "-factors.json")
                registered(pairs, pair_path)
                registered(factor_effects(pairs), fx_path)
                markers.extend((pair_path, fx_path))
                if cohort in ("own", "cross") and role == "paired" and stage == "native":
                    for a in ARMS:
                        if a == "fused":
                            continue
                        vals = pairs[a + "-vs-shape"]
                        checks = {}
                        for k in (*GATE, "level_vs_fused"):
                            q = (
                                pairs[a + "-vs-fused"][SCREEN[0]]
                                if k == "level_vs_fused"
                                else vals[k]
                            )
                            checks[k] = bool(
                                q["sources"] == count
                                and not q["undefined_sources"]
                                and (
                                    q["mean_delta"] < 0
                                    if k in (*SCREEN[:3], "level_vs_fused")
                                    else q["mean_delta"] <= 0
                                )
                            )
                        screen.append(
                            dict(seed=seed, origin=origin, cohort=cohort, arm=a, checks=checks)
                        )
    primary = [r for r in screen if r["arm"] == "long_absolute"]
    if len(primary) != 8:
        raise ValueError("missing prospective cell")
    registered(
        dict(
            primary="long_absolute",
            advance=all(all(r["checks"].values()) for r in primary),
            screen=screen,
            counts=counts,
            case_stage_rows=len(rows),
        ),
        root / "decision.json",
    )
    receipt(
        [
            root / "freeze-complete.json",
            root / "inputs.json",
            root / "renders.json",
            root / "endpoint-complete.json",
            root / "decision.json",
            *markers,
        ],
        root / "complete.json",
    )


def review(root, c, workers):
    checked_receipt(root / "freeze-complete.json")
    prior = Path(c["p91"])
    checked_receipt(prior / "inputs.json")
    files = []
    for path, h in read(prior / "inputs.json")["files"].items():
        p = Path(path)
        if p.suffix == ".sxa":
            dest = root / p.relative_to(prior)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copyfile(p, dest)
            if sha256_file(dest) != h:
                raise ValueError("changed paired PCM")
            files.append(dest)
    receipt([prior / "inputs.json", *files], root / "inputs.json")
    frozen = read(root / "frozen.json")
    verify(frozen["hashes"])
    models = {
        k: v
        for k, v in frozen["models"].items()
        if "/" in k and k.split("/")[1] in set(ARMS) - {"fused"}
    }
    if len(models) != 12:
        raise ValueError("incomplete new models")
    tasks = [
        (root, c["binary"], models, r, role, c["p89"])
        for r in c["probes"]
        for role in ("paired", "clean")
    ]
    tasks.extend((root, c["binary"], models, r, "aac", c["p89"]) for r in c["aac"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(render, tasks), 1):
            if i % 32 == 0:
                print("completed native cases", i, flush=True)
    receipt(
        [
            root / "renders" / (r["id"] + "-" + role) / "complete.json"
            for _, _, _, r, role, _ in tasks
        ],
        root / "renders.json",
    )
    correspondence(root, c, before=False)
    assess(root, c)
