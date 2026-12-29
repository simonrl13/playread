"""Gap recovery from leftover boxes (tracking/recover.py) and the screen-moment tracking
diagnosis (tracking/screen_diag.py), on small synthetic tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from playread.tracking.recover import RecoverConfig, masked_check, recover_part
from playread.tracking.screen_diag import DiagConfig, slot_window

DT = 0.1
CFG = RecoverConfig()


def _box(x, y):
    """A pixel box that encodes the court position, so boxes are unique per position."""
    return {"x0": 100 * x, "y0": 100 * y, "x1": 100 * x + 40, "y1": 100 * y + 90}


def _rows(player, team, pts, frames):
    return pd.DataFrame(
        [
            {
                "frame": f,
                "t": f * DT,
                "player": player,
                "team_id": team,
                "x": x,
                "y": y,
                **_box(x, y),
            }
            for f, (x, y) in zip(frames, pts, strict=True)
        ]
    )


def _frames(n):
    return pd.DataFrame({"frame": np.arange(n), "t": np.arange(n) * DT})


def test_a_leftover_box_on_the_players_path_fills_the_gap():
    # A walks along x at 1 m/s, seen except frames 10-14; a leftover box sits on his line
    frames = [f for f in range(25) if not 10 <= f <= 14]
    rows = _rows("L:A", "L", [(f * 0.1, 0.0) for f in frames], frames)
    boxes = pd.DataFrame(
        [
            {"frame": 12, "x": 1.2, "y": 0.1, **_box(1.2, 0.1)},
            {"frame": 13, "x": 5.0, "y": 5.0, **_box(5.0, 5.0)},
        ]
    )
    allb = pd.concat([rows[["frame", "x", "y", "x0", "y0", "x1", "y1"]], boxes])
    r = recover_part(rows, allb, _frames(25), CFG)
    assert list(r["frame"]) == [12]  # the far box (frame 13) is nobody's
    assert r["player"].iloc[0] == "L:A" and r["recovered"].all()


def test_a_box_two_players_want_equally_goes_to_nobody():
    frames = [f for f in range(20) if f != 10]
    a = _rows("L:A", "L", [(0.0, 0.0)] * len(frames), frames)
    b = _rows("D:A", "D", [(1.0, 0.0)] * len(frames), frames)
    rows = pd.concat([a, b], ignore_index=True)
    mid = pd.DataFrame([{"frame": 10, "x": 0.5, "y": 0.0, **_box(0.5, 0.0)}])
    assert recover_part(rows, mid, _frames(20), CFG).empty
    near_a = pd.DataFrame([{"frame": 10, "x": 0.1, "y": 0.0, **_box(0.1, 0.0)}])
    r = recover_part(rows, near_a, _frames(20), CFG)
    assert list(r["player"]) == ["L:A"]


def test_a_path_is_extended_at_most_max_extend_s_past_its_last_sighting():
    frames = list(range(10))
    rows = _rows("L:A", "L", [(0.0, 0.0)] * 10, frames)
    boxes = pd.DataFrame(
        [{"frame": f, "x": 0.05, "y": 0.0, **_box(0.05 + f / 1000, 0.0)} for f in range(10, 30)]
    )
    r = recover_part(rows, boxes, _frames(30), CFG)
    assert 18 <= r["frame"].max() <= 9 + int(round(CFG.max_extend_s / DT))
    assert r["frame"].min() == 10


def test_masked_check_gives_hidden_boxes_back_to_their_player():
    n = 60
    a = _rows("L:A", "L", [(f * 0.1, 0.0) for f in range(n)], list(range(n)))
    b = _rows("L:B", "L", [(f * 0.1, 6.0) for f in range(n)], list(range(n)))
    lu = pd.concat([a, b], ignore_index=True).assign(possession_id=1, part=0)
    boxes = lu[["frame", "x", "y", "x0", "y0", "x1", "y1"]]
    poss = pd.DataFrame({"possession_id": [1], "parts": [[[0.0, n * DT]]]})
    res = masked_check(lu, boxes, poss, _frames(n), CFG, share=0.3, seed=3)
    assert res["hidden"] > 0
    assert res["right"] == 1.0 and res["wrong_slot"] == 0.0 and res["wrong_box"] == 0.0


def test_slot_window_counts_seen_guessed_open_and_why():
    times, frames = np.arange(30) * DT, np.arange(30)
    seen_f = [f for f in range(30) if f not in (14, 15, 16)]
    lu = _rows("L:A", "L", [(0.0, 0.0)] * len(seen_f), seen_f).assign(entity_id="e1")
    rep = pd.DataFrame(
        {
            "frame": frames,
            "t": times,
            "player": "L:A",
            "x": 0.0,
            "y": 0.0,
            "guess": [f in (14, 15) for f in frames],
        }
    )
    rep = rep[rep["frame"] != 16]  # 16: no position at all
    dets = pd.DataFrame(
        [
            {"frame": 14, "cls": "player", "x": 0.3, "y": 0.0},  # a box nobody took
            {"frame": 15, "cls": "referee", "x": 0.2, "y": 0.0},  # only a referee there
        ]
    )
    r = slot_window("L:A", 1.5, times, frames, lu, rep, dets, DiagConfig())
    assert r["samples"] == 21
    assert np.isclose(r["seen"], 18 / 21) and np.isclose(r["guessed"], 2 / 21)
    assert np.isclose(r["open"], 1 / 21)
    assert r["cause_unassigned"] == 1 and r["cause_referee"] == 1 and r["cause_none"] == 1
    assert r["fragments"] == 1 and r["jumps"] == 0


def test_slot_window_out_of_view_when_the_position_projects_outside_the_picture():
    times, frames = np.arange(10) * DT, np.arange(10)
    lu = _rows("L:A", "L", [(0.0, 0.0)] * 9, list(range(9))).assign(entity_id="e1")
    rep = pd.DataFrame(
        {"frame": frames, "t": times, "player": "L:A", "x": 0.0, "y": 0.0, "guess": frames == 9}
    )
    off = np.array([[1.0, 0, 5000.0], [0, 1.0, 0], [0, 0, 1.0]])  # x -> pixel x + 5000
    dets = pd.DataFrame(columns=["frame", "cls", "x", "y"])
    r = slot_window("L:A", 0.5, times, frames, lu, rep, dets, DiagConfig(), {9: off})
    assert r["cause_out_of_view"] == 1 and r["cause_none"] == 0
