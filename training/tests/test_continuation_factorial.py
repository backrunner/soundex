"""The P84 treatment changes crop time while preserving draw composition."""

from collections import defaultdict

from data.causal_study import SAMPLES
from evaluation.restoration_evidence import strict_paired_recordings
from scripts.run_continuation_factorial import MATCH, effects, paired_schedules


def test_short_sources_use_distinct_times_and_never_revisit_original_warmup():
    rows = {}
    schedule = {"specs": [], "draws": []}
    for draw in range(8):
        group = []
        for slot in range(5):
            source = f"source-{draw}-{slot}"
            row = {
                "source_checksum": source,
                "track_id": source,
                "corpus": "speech_library" if slot == 4 else "music_library",
                "codec_id": "mp3",
                "channel_role": "mono",
                "sample_rate": 48000,
                "split": "train",
                "held_out": False,
                "length_samples": (4 if slot == 4 else 24) * SAMPLES,
                "start_sample": 120,
                "row_id": source,
            }
            rows[source] = row
            # Two views of the same physical time span in separate manifest rows.
            rows[source + "-alias"] = {**row, "row_id": source + "-alias"}
            group.append(len(schedule["specs"]))
            schedule["specs"].append({"row_id": source, "start": 0, "gain_db": 0.0})
        schedule["draws"].append(group)
    fit = list(range(8))
    banks = paired_schedules(schedule, rows, fit)
    assert banks == paired_schedules(schedule, rows, fit)
    positions = defaultdict(set)
    for repeat, fresh in zip(banks["repeat"], banks["fresh"], strict=True):
        for old, new in zip(repeat, fresh, strict=True):
            before, after = rows[old["row_id"]], rows[new["row_id"]]
            assert all(before[k] == after[k] for k in MATCH)
            assert new["start"] >= SAMPLES and new["start"] + SAMPLES <= after["length_samples"]
            positions[after["source_checksum"]].add(new["start"] + after["start_sample"])
    assert len(positions) == 40 and all(len(starts) == 8 for starts in positions.values())


def test_interaction_is_difference_of_paired_effects_with_recording_as_unit():
    records = [
        {"path": arm, "case": case, "source": source, "scores": {"error": value}}
        for source, case, factor in [("x", "0", 2), ("x", "1", 4), ("y", "2", 7)]
        for arm, value in [("r1", 5), ("f1", 5 - factor), ("r64", 8), ("f64", 8 - 2 * factor)]
    ]
    deltas = effects(records, "f64", "r64", "e64") + effects(records, "f1", "r1", "e1")
    result = strict_paired_recordings(deltas, "e64", "e1")["error"]
    assert result["source_deltas"] == {"x": -3, "y": -7}
    assert result["mean_delta"] == -5
