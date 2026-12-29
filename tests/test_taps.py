import math

import pytest

from playread.labeling.schema import LabelError
from playread.labeling.taps import (
    clip_to_video,
    draw_tap_set,
    match_times,
    merge_double,
    score_taps,
    validate_tap_label,
)


def test_draw_is_seeded_and_split_10_20():
    a = draw_tap_set(range(58), 30, 10, seed=7)
    assert a == draw_tap_set(range(58), 30, 10, seed=7)
    assert len({d["possession_id"] for d in a}) == 30
    assert sum(d["split"] == "tune" for d in a) == 10
    assert [d["order"] for d in a] == list(range(30))
    assert a != draw_tap_set(range(58), 30, 10, seed=8)
    with pytest.raises(ValueError):
        draw_tap_set(range(20), 30, 10, seed=7)


def test_clip_time_maps_across_a_cut():
    seg = [[0.0, 100.0, 10.0], [10.0, 200.0, 5.0]]  # 10 s from 100, then 5 s from 200
    assert clip_to_video(3.0, seg) == pytest.approx(103.0)
    assert clip_to_video(11.0, seg) == pytest.approx(201.0)
    assert clip_to_video(99.0, seg) == pytest.approx(205.0)


def test_label_needs_taps_or_nothing():
    ok = validate_tap_label(
        {"taps": [{"type": "cut", "t": 2}], "nothing": False, "elapsed_s": 9}, 10
    )
    assert ok["taps"] == [{"type": "cut", "t": 2.0}]
    assert validate_tap_label({"taps": [], "nothing": True, "elapsed_s": 9}, 10)["nothing"]
    for bad in (
        {"taps": [], "nothing": False, "elapsed_s": 9},
        {"taps": [{"type": "cut", "t": 2}], "nothing": True, "elapsed_s": 9},
        {"taps": [{"type": "screen", "t": 2}], "nothing": False, "elapsed_s": 9},
        {"taps": [{"type": "cut", "t": 30}], "nothing": False, "elapsed_s": 9},
    ):
        with pytest.raises(LabelError):
            validate_tap_label(bad, 10)


def test_double_press_is_one_action():
    assert merge_double([5.0, 5.4, 7.0, 7.9, 9.0], 1.0) == [5.0, 7.0, 9.0]


def test_matching_is_one_to_one_closest_first():
    assert match_times([5.0], [4.5, 5.2], 1.0) == 1
    assert match_times([5.0, 5.9], [5.5], 1.0) == 1
    assert match_times([5.0, 6.5], [5.8, 6.0], 1.0) == 2
    assert match_times([5.0], [6.0], 1.0) == 1  # the window is inclusive
    assert match_times([5.0], [6.01], 1.0) == 0


def test_scores_per_type_pooled_and_screen():
    poss = [
        {
            "taps": [
                {"type": "pick_and_roll", "t": 10.0},
                {"type": "pick_and_roll", "t": 10.3},  # double press
                {"type": "cut", "t": 14.0},
            ],
            "detections": [
                {"type": "off_ball_screen", "t": 10.2},  # right moment, wrong kind of screen
                {"type": "cut", "t": 14.8},
                {"type": "handoff", "t": 20.0},
            ],
        },
        {"taps": [], "detections": [{"type": "cut", "t": 3.0}]},  # nothing tapped
    ]
    s = score_taps(poss, 1.0)
    assert s["possessions"] == 2
    assert (s["pick_and_roll"]["tp"], s["pick_and_roll"]["taps"]) == (0, 1)
    assert s["cut"]["tp"] == 1 and s["cut"]["detections"] == 2 and s["cut"]["precision"] == 0.5
    assert (s["all"]["tp"], s["all"]["taps"], s["all"]["detections"]) == (1, 2, 4)
    assert s["screen"]["tp"] == 1 and s["screen"]["recall"] == 1.0
    assert math.isnan(s["isolation"]["precision"]) and math.isnan(s["isolation"]["recall"])


def test_split_rows_keeps_games_apart_in_a_multi_game_set():
    import pandas as pd

    from playread.labeling.taps import split_rows

    clips = [
        {
            "key": "t00",
            "possession_id": 5,
            "game_id": "g5",
            "split": "test",
            "segments": [[0.0, 100.0, 10.0]],
            "usable": True,
        },
        {
            "key": "t01",
            "possession_id": 5,
            "game_id": "g6",
            "split": "test",
            "segments": [[0.0, 200.0, 10.0]],
            "usable": False,
        },
    ]
    taps = {k: {"labels": {"taps": [{"type": "cut", "t": 1.0}]}} for k in ("t00", "t01")}
    pred = pd.DataFrame(
        {
            "game_id": ["g5", "g6"],
            "possession_id": [5, 5],
            "type": ["cut", "cut"],
            "t": [101.0, 150.0],
        }
    )
    rows, usable = split_rows(clips, taps, pred, "test")
    assert [len(r["detections"]) for r in rows] == [1, 0]  # g6's t=150 is outside its clip
    assert usable == [True, False]
    try:
        split_rows(clips, taps, pred.drop(columns="game_id"), "test")
    except Exception as e:  # noqa: BLE001
        assert "game_id" in str(e)
    else:
        raise AssertionError("a multi-game set needs game_id in pred")
