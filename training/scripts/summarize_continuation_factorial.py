"""Export P84 recording-level comparisons, signed intervals and codec strata.

SPDX-License-Identifier: Apache-2.0
"""

import argparse
import csv
import itertools
from pathlib import Path

from evaluation.reporting import sha256_file
from evaluation.restoration_evidence import direction, strict_paired_recordings
from scripts.run_consistency_followup import read, registered
from scripts.run_continuation_factorial import CONTRASTS, effects
from scripts.run_longform_review import checked_receipt

WAVE_METRICS = (
    "mr",
    "hf_sc",
    "hf_shape",
    "hf_envelope",
    "hf_dynamics",
    "hf_spectral_dynamics",
    "hf_magnitude_error_rms",
    "hf_spectral_dynamics_error_rms",
    "hf8k_rms",
    "hf_complex",
    "full_pcm_error_rms",
    "low8k_rms",
    "hop_boundary_difference_rms",
    "band8000_sc",
    "band12000_sc",
    "band16000_sc",
)


def table_row(labels, metric, stats):
    ci = stats.get("paired_source_bootstrap_95", [None, None])
    values = list(stats.get("source_deltas", {}).values())
    control = stats.get("control_mean")
    interaction = labels[-1] == "interaction"
    return [
        *labels,
        metric,
        stats["sources"],
        len(stats["undefined_sources"]),
        stats.get("candidate_mean"),
        control,
        stats.get("mean_delta"),
        *ci,
        100 * stats["mean_delta"] / control if control and not interaction else None,
        direction(stats),
        sum(v < 0 for v in values),
        sum(v == 0 for v in values),
        sum(v > 0 for v in values),
    ]


def write_panel(writer, labels, results):
    for comparison, metrics in results.items():
        keys = metrics if labels[4] == "direct" else WAVE_METRICS
        for key in keys:
            writer.writerow(table_row([*labels, comparison], key, metrics[key]))


def run(root, output):
    checked_receipt(root / "complete.json")
    output.mkdir(parents=True, exist_ok=False)
    writer_fields = [
        "population",
        "role",
        "corpus",
        "origin",
        "stage",
        "codec",
        "comparison",
        "metric",
        "defined_recordings",
        "undefined_recordings",
        "candidate_mean",
        "control_mean",
        "mean_delta",
        "ci95_low",
        "ci95_high",
        "delta_percent_of_control",
        "direction",
        "lower_error_recordings",
        "equal_recordings",
        "higher_error_recordings",
    ]
    with (output / "comparisons.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(writer_fields)
        for path in sorted((root / "assessment").glob("*/*/*/*/*.json")):
            pop, role, corpus, origin = path.relative_to(root / "assessment").parts[:-1]
            write_panel(writer, [pop, role, corpus, origin, path.stem, "all"], read(path))
    # Retain descriptive codec/recording heterogeneity on the primary native panel.
    # Several codec strata contain only one source. No independent confidence follows.
    records = [
        r
        for r in read(root / "records.json")
        if r["population"] == "transfer"
        and r["role"] == "paired"
        and r["corpus"] == "music_library"
        and r["path"].startswith("native/")
    ]
    with (output / "music-codecs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(writer_fields)
        for origin, codec in itertools.product(
            read(root / "registration.json")["origins"],
            sorted({r["sample"]["row"]["codec_id"] for r in records}),
        ):
            rows = [r for r in records if r["sample"]["row"]["codec_id"] == codec]
            prefix = "native/" + origin + "/"
            results = {
                a + "-vs-" + b: strict_paired_recordings(rows, prefix + a, prefix + b)
                for a, b in CONTRASTS
            }
            d = effects(rows, prefix + "fresh64", prefix + "repeat64", "e64") + effects(
                rows, prefix + "fresh1", prefix + "repeat1", "e1"
            )
            results["interaction"] = strict_paired_recordings(d, "e64", "e1")
            write_panel(
                writer, ["transfer", "paired", "music_library", origin, "native", codec], results
            )
    registered(
        {
            "run_receipt": sha256_file(root / "complete.json"),
            "summary_script": sha256_file(Path(__file__)),
            "files": {str(p): sha256_file(p) for p in output.glob("*.csv")},
        },
        output / "complete.json",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.run.resolve(), args.output.resolve())
