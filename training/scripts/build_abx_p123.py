"""P123 blinded A/B/X pack: can the listener hear each damage, and is the new chain closer?

Passages come from the exposed P115/P114 64-s excerpts, in the same fixed 10-s
window as P118 (seconds-20 to seconds-10), selected by physical criteria fixed
here before any stimulus is written (computed on that window):

* stereo: Vorbis q3 or MP3 64; untreated 8-14 kHz side/mid at least 6 dB below
  the reference's, and reference 8-14 kHz side at least -60 dBFS;
* holes: MP3 64; untreated retained-band hole fraction at least 0.15;
* hf: reference minus untreated energy above 11 kHz at least 10 dB, and the
  reference above 11 kHz at least -45 dB relative to its whole program.

Three passages per category in seeded order, distinct works across categories.
Part 1 (ABX): reference versus untreated. Part 2 (closer to reference R,
forced choice): new versus untreated and new versus envelope only. "new" is
bounded P115-A seed 1 envelope + P122 hole filling + P121 learned stereo seed 1
(proxy, SmoothKnee; seed 1 by the lowest-registered-seed rule). The key stays
outside the listener folder. SPDX-License-Identifier: Apache-2.0
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation import missing_band as mb  # noqa: E402
from evaluation import stereo_detail  # noqa: E402
from evaluation.reporting import write_json_report  # noqa: E402
from evaluation.rust_bridge import read_sxa  # noqa: E402
from scripts import diagnose_stereo_learned_p121 as d121  # noqa: E402

SEED, PER_CATEGORY = 123, 3
EVAL_RUN = d121.d120.EVAL_RUN
BEGIN = d121.BEGIN
CRITERIA = {
    "stereo": "codec in (vorbis-vbr-q3, mp3-cbr-64); untreated 8-14 kHz side/mid >= 6 dB below reference; reference 8-14 kHz side >= -60 dBFS",
    "holes": "codec mp3-cbr-64; untreated retained-band hole fraction >= 0.15",
    "hf": "reference - untreated energy above 11 kHz >= 10 dB; reference above 11 kHz >= -45 dB re its whole program",
}


def window(case):
    dry, rate = read_sxa(case["input"])
    ref, _ = read_sxa(case["ref"])
    start = BEGIN + (case["seconds"] - 20) * rate
    return dry[start : start + 10 * rate], ref[start : start + 10 * rate], rate, start


def treble_width(x, rate):
    spec, hz = mb.calibrated_stft(x, rate)
    sel = (hz >= 8000) & (hz < 14000)
    mid, side = (spec[0] + spec[1]) / 2, (spec[0] - spec[1]) / 2
    em, es = (
        np.mean(np.sum(np.abs(mid[:, sel]) ** 2, -1)),
        np.mean(np.sum(np.abs(side[:, sel]) ** 2, -1)),
    )
    return 10 * np.log10((es + 1e-30) / (em + 1e-30)), 10 * np.log10(es + 1e-30)


def above(x, rate, hz_lo=11000):
    spectrum = np.abs(np.fft.rfft(x, axis=0)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / rate)
    return spectrum[f >= hz_lo].sum(), spectrum.sum()


def eligibility(case):
    dry, ref, rate, _ = window(case)
    out = {}
    if case["codec"] in ("vorbis-vbr-q3", "mp3-cbr-64"):
        (sm_d, _), (sm_r, side_r) = treble_width(dry, rate), treble_width(ref, rate)
        out["stereo"] = bool(sm_r - sm_d >= 6.0 and side_r >= -60.0)
    if case["codec"] == "mp3-cbr-64":
        out["holes"] = bool(stereo_detail.hole_scores(dry, ref, dry, rate)["hole_fraction"] >= 0.15)
    (hd, _), (hr, total_r) = above(dry, rate), above(ref, rate)
    out["hf"] = bool(
        10 * np.log10((hr + 1e-30) / (hd + 1e-30)) >= 10.0
        and 10 * np.log10((hr + 1e-30) / total_r) >= -45.0
    )
    return out


def render_new(case):
    """Envelope + holes + learned stereo (seed 1) for one case, full length."""
    import torch

    from evaluation import envelope_fill as ef
    from evaluation import hole_fill, stereo_fill
    from models.envelope_predictor import FFT_SIZE, HOP, stft_power
    from scripts.run_envelope_native_p110 import smooth_knee

    torch.set_num_threads(4)
    dry, rate = read_sxa(case["input"])
    env_model = d121.d117.load(d121.d117.MODELS["p115A_s1"])
    filled, inputs = [], []
    for c in range(2):
        pcm = dry[:, c].astype(np.float64)
        power, spec = stft_power(pcm)
        padded = np.concatenate(
            [np.zeros(FFT_SIZE - HOP), pcm, np.zeros(len(spec) * HOP - len(pcm))]
        )
        frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::HOP][: len(spec)]
        bw, needs = ef.detector(spec, frames, rate)
        target = ef.predict_bounded(env_model, power, rate, *d121.CONTEXT)
        out = ef.fill_channel(
            pcm,
            rate,
            "band_deficit",
            model=env_model,
            gate_db=d121.GATE,
            context=d121.CONTEXT,
            return_spectrum=True,
        )[0]
        filled.append(hole_fill.fill(out, power, target, needs, bw, rate, channel=c))
        inputs.append(spec)
    mid_pcm = dry.astype(np.float64).mean(1)
    mid_spec = (inputs[0] + inputs[1]) / 2
    padded = np.concatenate(
        [np.zeros(FFT_SIZE - HOP), mid_pcm, np.zeros(len(mid_spec) * HOP - len(mid_pcm))]
    )
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::HOP][: len(mid_spec)]
    bw_mid, needs_mid = ef.detector(mid_spec, frames, rate)
    deficit = stereo_fill.predict_side_deficit(
        d121.load_stereo(1), inputs[0], inputs[1], rate, d121.CONTEXT
    )
    left, right = stereo_fill.restore_learned(
        filled[0], filled[1], inputs[0], inputs[1], rate, deficit, bw_mid, needs_mid
    )
    return smooth_knee(np.stack([ef.wola(left, len(dry)), ef.wola(right, len(dry))], 1))


def write_trial(directory, signals, rate):
    peak = max(float(np.max(np.abs(w))) for w in signals.values())
    gain = min(1.0, 0.89 / max(peak, 1e-12))
    directory.mkdir(parents=True)
    for name, wave in signals.items():
        sf.write(
            directory / f"{name}.wav", (wave * gain).astype(np.float32), rate, subtype="PCM_24"
        )
    return gain


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    cases = [c for c in json.loads((EVAL_RUN / "cases.json").read_text()) if c["role"] == "paired"]
    eligible = {c["id"]: eligibility(c) for c in cases}
    rng = np.random.default_rng(SEED)
    order = [cases[int(i)] for i in rng.permutation(len(cases))]
    chosen, used = {}, set()
    for category in ("stereo", "holes", "hf"):
        chosen[category] = []
        for c in order:
            if len(chosen[category]) == PER_CATEGORY:
                break
            if eligible[c["id"]].get(category) and c["source"] not in used:
                chosen[category].append(c["id"])
                used.add(c["source"])
    trials = []
    for category, ids in chosen.items():
        for cid in ids:
            trials.append(
                {
                    "kind": "abx",
                    "category": category,
                    "case": cid,
                    "pair": ["reference", "untreated"],
                }
            )
            trials.append(
                {"kind": "closer", "category": category, "case": cid, "pair": ["new", "untreated"]}
            )
            trials.append(
                {
                    "kind": "closer",
                    "category": category,
                    "case": cid,
                    "pair": ["new", "envelope_only"],
                }
            )
    trials = [trials[int(i)] for i in rng.permutation(len(trials))]
    for t in trials:
        t["a_is"] = t["pair"][int(rng.integers(2))]
        t["x_is"] = t["pair"][int(rng.integers(2))] if t["kind"] == "abx" else None
    write_json_report(
        {
            "study": "p123-abx",
            "seed": SEED,
            "criteria": CRITERIA,
            "eligible_counts": {
                k: sum(v.get(k, False) for v in eligible.values()) for k in CRITERIA
            },
            "chosen": chosen,
            "trials": trials,
            "new": "bounded P115-A s1 envelope + P122 holes + P121 learned stereo s1 (proxy, SmoothKnee)",
            "envelope_only": "native bounded P115-A s1 render (long-evaluation-p117)",
            "window": "seconds-20 to seconds-10 of each scored excerpt",
        },
        a.out / "frozen-plan.json",
    )
    by_id = {c["id"]: c for c in cases}
    rendered = {cid: render_new(by_id[cid]) for ids in chosen.values() for cid in ids}
    listen = a.out / "listening"
    manifest, key = [], {}
    for i, t in enumerate(trials, 1):
        case = by_id[t["case"]]
        dry, ref, rate, start = window(case)
        env, _ = read_sxa(EVAL_RUN / "renders" / case["id"] / "p115A_s1_bounded" / "output.sxa")
        sources = {
            "reference": ref,
            "untreated": dry,
            "envelope_only": env[start : start + 10 * rate],
            "new": rendered[case["id"]][start : start + 10 * rate],
        }
        b_is = t["pair"][1] if t["a_is"] == t["pair"][0] else t["pair"][0]
        signals = {"A": sources[t["a_is"]], "B": sources[b_is]}
        if t["kind"] == "abx":
            signals["X"] = sources[t["x_is"]]
        else:
            signals["R"] = sources["reference"]
        trial_id = f"trial-{i:02d}"
        gain = write_trial(
            listen / trial_id, {k: v.astype(np.float64) for k, v in signals.items()}, rate
        )
        manifest.append(
            {
                "id": trial_id,
                "kind": t["kind"],
                "files": {k: f"{trial_id}/{k}.wav" for k in signals},
            }
        )
        key[trial_id] = {**t, "b_is": b_is, "common_gain": gain, "source": case["source"]}
    write_json_report(key, a.out / "answer-key.json")
    template = (ROOT / "evaluation/abx.html").read_text()
    data = json.dumps({"protocol": "soundex-p123-abx-v1", "trials": manifest}).replace(
        "<", "\\u003c"
    )
    (listen / "index.html").write_text(template.replace("__TRIAL_DATA__", data))
    (listen / "README.txt").write_text(
        "Local blinded A/B/X study. Open index.html in a browser, same headphones and volume throughout. "
        "ABX trials: decide whether X is A or B. Closer trials: choose which of A or B is closer to the reference R; "
        "any audible difference from R counts against a version. Export answers locally when done. "
        "The answer key is outside this folder; do not open it before finishing. Material: licensed CC works "
        "(credits in the evaluation catalogs), cropped, codec degraded or processed for local evaluation.\n"
    )
    import csv

    from scripts import run_envelope_p108 as p108

    used_sources = {by_id[c]["source"] for ids in chosen.values() for c in ids}
    catalogs = [
        p108.REPO / "data/runs/reserved-panel-p115-20261125/evaluation-catalog.jsonl",
        p108.REPO / "data/runs/reserved-panel-p114-20261124/evaluation-catalog.jsonl",
    ]
    with (listen / "CREDITS.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["title", "author", "source", "license", "changes"])
        for path in catalogs:
            for row in p108.jsonl(path):
                if row["audio_sha256"] in used_sources:
                    writer.writerow(
                        [
                            row.get("recording_title", row["id"]),
                            row.get("author", "unknown"),
                            row["source_page"],
                            row["license_url"],
                            "Cropped, resampled, codec degraded or processed for local comparative evaluation; common playback gain. Original license retained, no artist endorsement.",
                        ]
                    )
    print(json.dumps({"trials": len(trials), "chosen": chosen, "pack": str(listen / "index.html")}))


if __name__ == "__main__":
    main()
