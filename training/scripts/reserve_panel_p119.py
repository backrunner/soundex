"""P119 confirmatory panel: rights-screened, isolated works never scored or trained on.

Reserves 32 stereo works from the verified P113 (non-electronic) and P114
(electronic) candidates that pass `data.rights_screen` (v3), after P88 isolation
against every history file and catalog (including the P112-P116 panels). Works
accepted for training (`expansion-review-acceptance.jsonl`) and their authors are
excluded, and works must be long enough for a 64-s scored excerpt. Written before the P119 confirmatory registration and any P119 audio.
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.rights_screen import POLICY_VERSION, screen  # noqa: E402
from scripts.reserve_panel_p113 import REPO, jsonl, reserve_verified  # noqa: E402

SOURCES = [
    REPO / "data/runs/reserved-panel-p113-20261124/verified-candidates.jsonl",
    REPO / "data/runs/reserved-panel-p114-20261124/verified-candidates.jsonl",
]
PROPOSAL = REPO / "data/catalogs/expansion-review-acceptance.jsonl"  # Accepted training works.
MIN_SECONDS = 90.0  # 68-s crop at 25% or 65% of the remaining duration, with margin.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    proposal = jsonl(PROPOSAL)
    proposed = {r["audio_sha256"] for r in proposal}
    proposed_authors = {r["author"] for r in proposal}

    def accept(row):
        return (
            row["audio_sha256"] not in proposed
            and row["author"] not in proposed_authors
            and row["source_quality"]["duration_seconds"] >= MIN_SECONDS
            and not screen(row, json.loads(Path(row["source_metadata_path"]).read_text()))
        )

    verified = [r for path in SOURCES for r in jsonl(path)]
    report = reserve_verified(
        a.out, verified, works=32, tag=119, study="p119-confirmatory-panel", accept=accept
    )
    report["rights_screen"] = POLICY_VERSION
    report["excluded_accepted_training"] = {
        "works": len(proposed),
        "authors": sorted(proposed_authors),
        "sha256": __import__("hashlib").sha256(PROPOSAL.read_bytes()).hexdigest(),
    }
    report["min_seconds"] = MIN_SECONDS
    (a.out / "reservation.json").write_text(json.dumps(report, indent=1))
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "isolated_stereo_eligible",
                    "reserved",
                    "unreserved_eligible",
                    "genres",
                    "authors",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
