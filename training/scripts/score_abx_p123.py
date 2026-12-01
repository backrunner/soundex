"""Score exported P123 ABX / Closer-to-Reference listening answers against an answer key."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def binomial_bucket(hits: int, total: int) -> dict[str, Any]:
    """Compute exact fair-coin binomial hit rate and one/two-sided tail p-values."""
    if total <= 0:
        return {
            "hits": 0,
            "total": 0,
            "rate": 0.0,
            "p_value_one_sided": 1.0,
            "p_value_two_sided": 1.0,
        }

    def pmf(k: int) -> float:
        return math.comb(total, k) * (0.5**total)

    p_obs = pmf(hits)
    p_one = min(1.0, sum(pmf(k) for k in range(hits, total + 1)))
    p_two = min(1.0, sum(pmf(k) for k in range(total + 1) if pmf(k) <= p_obs + 1e-12))
    return {
        "hits": hits,
        "total": total,
        "rate": hits / total,
        "p_value_one_sided": p_one,
        "p_value_two_sided": p_two,
    }


def score_answers(answers_payload: dict[str, Any], answer_key: dict[str, Any]) -> dict[str, Any]:
    """Score exported `soundex-p123-abx-v1` responses against an answer-key dictionary."""
    answers = answers_payload.get("answers", {})
    missing = [
        tid
        for tid in sorted(answer_key)
        if not answers.get(tid) or answers[tid].get("answer") not in ("A", "B")
    ]
    if missing:
        raise ValueError(f"Incomplete answers for trials: {', '.join(missing)}")

    abx_hits = abx_total = 0
    untreated_hits = untreated_total = 0
    env_hits = env_total = 0
    by_cat: dict[str, list[int]] = {}
    by_conf: dict[str, list[int]] = {}
    rows = []

    for tid in sorted(answer_key):
        meta = answer_key[tid]
        resp = answers[tid]
        ans = resp["answer"]
        conf = (resp.get("confidence") or "unspecified").strip() or "unspecified"
        notes = resp.get("notes") or ""
        chosen_system = meta["a_is"] if ans == "A" else meta["b_is"]

        if meta["kind"] == "abx":
            target = meta["x_is"]
            matched = chosen_system == target
            abx_total += 1
            abx_hits += int(matched)
        else:
            target = "new"
            matched = chosen_system == "new"
            pair = meta.get("pair", [])
            if "untreated" in pair:
                untreated_total += 1
                untreated_hits += int(matched)
            elif "envelope_only" in pair:
                env_total += 1
                env_hits += int(matched)

        cat = meta["category"]
        by_cat.setdefault(cat, [0, 0])
        by_cat[cat][1] += 1
        by_cat[cat][0] += int(matched)

        by_conf.setdefault(conf, [0, 0])
        by_conf[conf][1] += 1
        by_conf[conf][0] += int(matched)

        rows.append(
            {
                "trial_id": tid,
                "kind": meta["kind"],
                "category": cat,
                "case": meta["case"],
                "a_is": meta["a_is"],
                "b_is": meta["b_is"],
                "target": target,
                "answer": ans,
                "confidence": conf,
                "matched": matched,
                "notes": notes,
            }
        )

    return {
        "protocol": answers_payload.get("protocol", "soundex-p123-abx-v1"),
        "listener": answers_payload.get("listener", ""),
        "equipment": answers_payload.get("equipment", ""),
        "abx_audibility": binomial_bucket(abx_hits, abx_total),
        "closer_new_vs_untreated": binomial_bucket(untreated_hits, untreated_total),
        "closer_new_vs_envelope": binomial_bucket(env_hits, env_total),
        "by_category": {k: binomial_bucket(v[0], v[1]) for k, v in sorted(by_cat.items())},
        "by_confidence": {k: binomial_bucket(v[0], v[1]) for k, v in sorted(by_conf.items())},
        "trials": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score blinded P123 ABX / Closer answers.")
    parser.add_argument("--answers", type=Path, required=True, help="Exported response JSON file")
    parser.add_argument("--key", type=Path, required=True, help="Pack answer-key.json file")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")
    args = parser.parse_args()

    payload = json.loads(args.answers.read_text())
    key = json.loads(args.key.read_text())
    report = score_answers(payload, key)
    rendered = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
