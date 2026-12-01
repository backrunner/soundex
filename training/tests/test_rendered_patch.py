import numpy as np
import pytest

from evaluation.head_export import session_for
from evaluation.rendered_patch import (
    CLEAN,
    CODES,
    FOLLOW,
    HOPS,
    PRIMARY,
    alternatives,
    direct_rms,
    intervene,
    player,
    select,
)


def test_rectangles_preserve_phase_and_unselected_bins():
    obs = np.zeros((HOPS, 2, 2, 129), np.float32)
    obs[:, :, 0] = -40
    pred = obs.copy()
    pred[:, :, 0] += 3
    pred[:, :, 1] = 0.5
    patch = np.full((HOPS, 2, 129), -1)
    patch[89:172, 0, 55] = 0
    patch[172:-1, 1, 98] = 3
    options = alternatives(obs, pred)
    got = intervene(pred, options, patch, "OFFR")
    np.testing.assert_array_equal(got[:, :, 1], pred[:, :, 1])
    np.testing.assert_array_equal(got[:, :, 0][patch < 0], pred[:, :, 0][patch < 0])
    np.testing.assert_array_equal(got[:, :, 0][patch == 0], obs[:, :, 0][patch == 0])
    assert np.all(got[:, :, 0][patch == 3] < -40)
    assert direct_rms(intervene(pred, options, patch, "OOOO"), obs, patch) == 0
    assert direct_rms(pred, obs, patch) > 0


@pytest.mark.parametrize("channels", [1, 2])
def test_playback_preserves_native_channel_order_and_counter(tmp_path, channels):
    tape = np.random.default_rng(17).normal(size=(HOPS, channels, 2, 129)).astype("f")
    path = tmp_path / "play.onnx"
    path.write_bytes(player(tape))
    s = session_for(path)
    state = np.zeros((channels, 1), "f")
    for index in range(4):
        pred, state = s.run(
            None,
            {
                "features": tape[0, :, :, None, :],
                "condition": np.zeros((channels, 1, 3), "f"),
                "context": np.zeros((channels, 1, 1538), "f"),
                "state": state,
            },
        )
        np.testing.assert_array_equal(pred[:, :, 0], tape[index])
        np.testing.assert_array_equal(state, np.full_like(state, index + 1))


def test_clean_and_no_reversal_oracles_exhaust_same_candidates():
    rows = {
        code: {
            "paired": dict.fromkeys((*PRIMARY, "direct_magnitude_rms"), 1.0),
            "clean": dict.fromkeys(CLEAN, 1.0),
        }
        for code in CODES
    }
    for code, score in (("RRRR", 0.1), ("OFOF", 0.5), ("RFFF", 0.3)):
        rows[code]["paired"] = dict.fromkeys((*PRIMARY, "direct_magnitude_rms"), score)
    rows["RRRR"]["clean"][CLEAN[1]] = 1.1
    rows["OORR"]["paired"][PRIMARY[0]] = 0.01
    got = select(rows)
    assert (got["magnitude"], got["joint"], got["joint_clean"], got["no_reverse"]) == (
        "OORR",
        "RRRR",
        "RFFF",
        "OFOF",
    )
    with pytest.raises(ValueError):
        select({FOLLOW: rows[FOLLOW]})


@pytest.mark.parametrize(("left_db", "joint_action"), [(-70, 2), (-50, 1)])
def test_fine_reference_choices_share_one_action_across_physical_channels(left_db, joint_action):
    from scripts.audit_patch_resolution import fine_maps

    obs = np.zeros((3, 2, 2, 129), np.float32)
    obs[:, :, 0] = -40
    pred = obs.copy()
    pred[:, :, 0] += 3
    ref = pred.copy()
    ref[:, 0, 0] = left_db
    patch = np.full((3, 2, 129), -1)
    patch[0, :, 80] = 0
    patch[1, 0, 80] = 0
    maps = fine_maps(obs, pred, patch, ref)
    # One channel requests reversal and the other needs the current prediction.
    assert maps["fine"][0, 80] == joint_action
    # Excluding the second channel reveals the opposite-magnitude opportunity.
    assert maps["fine"][1, 80] == 2 and maps["fine_fo"][1, 80] == 1
    assert maps["same_mask"][1, 80] == 1
    # A bin outside both native masks has an exact three-way tie.
    assert np.all(maps["fine"][2] == 0)
