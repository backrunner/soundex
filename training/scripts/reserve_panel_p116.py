"""P116 long-stream panel: rights-screened, isolated works not earmarked for training.

Reserves 24 stereo works from the verified P113 (non-electronic) and P114
(electronic) candidates that pass `data.rights_screen` (v3), after P88 isolation
against every history file and catalog (including the P112-P115 panels). Works
proposed for P115 training (`expansion-acceptance-proposal-20261125.jsonl`) and
their authors are excluded so the P115 training pool is unaffected, and works
must be long enough for a 64-s scored excerpt. Written before any P116 scoring.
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
PROPOSAL = REPO / "data/source-discovery/expansion-acceptance-proposal-20261125.jsonl"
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
        a.out, verified, works=24, tag=116, study="p116-long-stream-panel", accept=accept
    )
    report["rights_screen"] = POLICY_VERSION
    report["excluded_p115_proposal"] = {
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
