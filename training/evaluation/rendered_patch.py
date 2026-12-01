"""Offline three-action spectra and exact finite-family selection for P101."""

import itertools

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from models.fused_spectrum import BURN

CODES = tuple("".join(row) for row in itertools.product("FOR", repeat=4))
FOLLOW = CODES[0]
PRIMARY = ("hf_magnitude_error_rms", "shape_change_power", "hf_attack_error_rms")
CLEAN = (PRIMARY[0], "full_pcm_error_rms")
HOPS = 256


def native_arrays(report):
    """Preserve the original channel order, native detector and localized magnitude weights."""
    hops = report["traces"]
    ch = report["channels"]
    obs, pred = [
        np.array([h[k] for h in hops], np.float32).reshape(HOPS, ch, 2, 129)
        for k in ("features", "prediction")
    ]
    weights = np.array([[v["magnitude_weights"] for v in h["dsp"]] for h in hops], np.float32)
    active = np.array([[v["active"] for v in h["dsp"]] for h in hops])
    hz = np.arange(129) * report["sample_rate"] / 256
    t = np.arange(HOPS)[:, None, None]
    mask = active[..., None] & (weights < 1) & (hz >= 8000) & (t >= BURN) & (t < HOPS - 1)
    region = 2 * (t >= (BURN + HOPS - 1) // 2).astype(int) + (hz >= 16000)
    patch = np.where(mask, region, -1)
    return obs, pred, patch


def linear(db):
    return np.power(10.0, np.clip(db.astype(np.float64), -200, 100) / 20)


def alternatives(obs, pred):
    reflected = np.clip(2 * linear(obs[:, :, 0]) - linear(pred[:, :, 0]), 1e-10, 1e5)
    return {"O": obs[:, :, 0], "R": (20 * np.log10(reflected)).astype(np.float32)}


def intervene(pred, options, patch, code):
    if code not in CODES:
        raise ValueError("invalid four-patch action")
    output = pred.copy()
    for i, action in enumerate(code):
        if action != "F":
            np.copyto(output[:, :, 0], options[action], where=patch == i)
    return output


def direct_rms(tape, reference, patch):
    delta = linear(tape[:, :, 0]) - linear(reference[:, :, 0])
    side = np.full(129, 2.0)
    side[[0, -1]] = 1.0
    power = np.sum(np.where(patch >= 0, delta**2, 0) * side, axis=-1) / (256 * 96)
    return float(np.sqrt(power[BURN:-1].mean()))


def player(tape):
    """Replay one fixed physical-channel spectrum per hop in the frozen native executable."""
    n, ch, planes, bins = tape.shape
    if (n, planes, bins) != (HOPS, 2, 129) or ch not in (1, 2) or not np.isfinite(tape).all():
        raise ValueError("invalid playback geometry or nonfinite spectra")
    kind = TensorProto.FLOAT
    spectrum = ["channels", 2, 1, 129]
    state = ["channels", 1]

    def field(name, shape):
        return helper.make_tensor_value_info(name, kind, shape)

    graph = helper.make_graph(
        [
            helper.make_node("ReduceMax", ["state"], ["counter"], keepdims=0),
            helper.make_node("Cast", ["counter"], ["index"], to=TensorProto.INT64),
            helper.make_node("Gather", ["tape", "index"], ["output"], axis=0),
            helper.make_node("Add", ["state", "one"], ["next_state"]),
        ],
        "offline-registered-spectrum-playback",
        [
            field("features", spectrum),
            field("context", ["channels", 1, 1538]),
            field("condition", ["channels", 1, 3]),
            field("state", state),
        ],
        [field("output", spectrum), field("next_state", state)],
        [
            numpy_helper.from_array(tape.reshape(n, ch, 2, 1, 129), "tape"),
            numpy_helper.from_array(np.float32(1), "one"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    helper.set_model_props(
        model,
        {
            "soundex.experimental": "p20-context-head-diagnostic",
            "soundex.deployable": "false",
            "soundex.width": "1",
        },
    )
    return model.SerializeToString()


def select(rows):
    """Maximize per-case rendered magnitude gain under prospectively fixed constraints."""
    if set(rows) != set(CODES):
        raise ValueError("the complete four-patch family is required")
    base = rows[FOLLOW]
    paired = [c for c in CODES if all(rows[c]["paired"][k] < base["paired"][k] for k in PRIMARY)]
    safe = [c for c in paired if all(rows[c]["clean"][k] <= base["clean"][k] for k in CLEAN)]

    def best(codes, key):
        return min([FOLLOW, *codes], key=lambda c: rows[c]["paired"][key])

    return {
        "follow": FOLLOW,
        "direct": best(CODES, "direct_magnitude_rms"),
        "magnitude": best(CODES, PRIMARY[0]),
        "joint": best(paired, PRIMARY[0]),
        "joint_clean": best(safe, PRIMARY[0]),
        "no_reverse": best([c for c in safe if "R" not in c], PRIMARY[0]),
        "always_observe": "OOOO",
        "always_reverse": "RRRR",
    }
