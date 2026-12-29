"""Milestone 3 action detectors (plays/actions.py) on synthetic trajectories, with the
committed video thresholds (configs/actions.yaml)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from playread.config import load_config
from playread.court.spec import NBA
from playread.plays.actions import ActionConfig, detect_actions
from playread.plays.view import build_view
from playread.tracking.video_views import possession_view
from tests.synthetic import follow, line, make_tracking, pnr_scene, still

CFG = load_config(ActionConfig, "actions")
CORNERS = {"o2": still(11.5, 6.5), "o3": still(11.5, -6.5), "o4": still(2.0, -6.0)}
DEFENSE = {
    "d0": still(7.0, 3.0),
    "d1": still(7.0, -3.0),
    "d2": still(10.8, 5.5),
    "d3": still(10.8, -5.5),
    "d4": still(3.5, -5.0),
}


def view_of(trk):
    return build_view(
        trk,
        offense_team="O",
        defense_team="D",
        start_frame=int(trk["frame"].min()),
        end_frame=int(trk["frame"].max()),
        attack_side=1,
        spec=NBA,
    )


def of_type(df, kind):
    return df[df["type"] == kind]


def test_handoff_at_the_moment_the_ball_changes_hands():
    giver = line((4.0, 3.0), (5.0, 1.0), 0.0, 1.5)
    receiver = line((5.4, 1.2), (5.4, -2.0), 1.5, 3.0)  # stands next to the giver, then leaves
    off = {"o0": giver, "o1": receiver, **CORNERS}

    def ball(t):
        return (*(giver(t) if t < 1.5 else receiver(t)), 1.0)

    acts = detect_actions(view_of(make_tracking(off, DEFENSE, ball, 3.0)), CFG)
    h = of_type(acts, "handoff")
    assert len(h) == 1
    assert abs(h["t"].iloc[0] - 1.5) <= 0.1
    assert (h["player_id"].iloc[0], h["other_id"].iloc[0]) == ("o1", "o0")


def test_a_pass_across_the_floor_is_not_a_handoff():
    off = {"o0": still(4.0, 4.0), "o1": still(4.0, -4.0), **CORNERS}

    def ball(t):  # held, then 0.8 s in the air, then held by o1
        if t < 1.0:
            return (4.0, 4.0, 1.0)
        if t < 1.8:
            return (4.0, 4.0 - 10 * (t - 1.0), 3.0)
        return (4.0, -4.0, 1.0)

    acts = detect_actions(view_of(make_tracking(off, DEFENSE, ball, 3.0)), CFG)
    assert of_type(acts, "handoff").empty


def test_cut_starts_at_the_first_fast_step_toward_the_rim():
    cutter = line((7.0, 6.0), (11.5, 0.5), 1.0, 2.4)  # ~5 m/s from t = 1.0
    off = {
        "o0": still(4.0, 0.0),
        "o1": cutter,
        "o2": still(11.5, -6.5),
        "o4": still(2.0, -6.0),
        "o3": still(4.0, 6.0),
    }
    acts = detect_actions(view_of(make_tracking(off, DEFENSE, follow(still(4.0, 0.0)), 4.0)), CFG)
    c = of_type(acts, "cut")
    assert list(c["player_id"]) == ["o1"]
    assert abs(c["t"].iloc[0] - 1.0) <= 0.5


def test_a_slow_drift_is_not_a_cut():
    drifter = line((7.0, 6.0), (10.0, 3.0), 0.0, 4.0)  # ~1 m/s
    off = {
        "o0": still(4.0, 0.0),
        "o1": drifter,
        "o2": still(11.5, -6.5),
        "o4": still(2.0, -6.0),
        "o3": still(4.0, 6.0),
    }
    acts = detect_actions(view_of(make_tracking(off, DEFENSE, follow(still(4.0, 0.0)), 4.0)), CFG)
    assert of_type(acts, "cut").empty


def _iso_scene(helper_near: bool):
    holder = line((4.5, 0.0), (10.5, 0.0), 2.0, 4.0)  # holds 2 s, then drives at 3 m/s
    off = {"o0": holder, **CORNERS, "o1": still(5.5, 1.5) if helper_near else still(3.0, 6.5)}
    return make_tracking(off, DEFENSE, follow(holder), 4.5)


def test_isolation_at_the_start_of_the_drive_with_teammates_spaced():
    i = of_type(detect_actions(view_of(_iso_scene(False)), CFG), "isolation")
    assert list(i["player_id"]) == ["o0"]
    assert abs(i["t"].iloc[0] - 2.0) <= 0.5


def test_no_isolation_with_a_teammate_next_to_the_holder():
    assert of_type(detect_actions(view_of(_iso_scene(True)), CFG), "isolation").empty


def test_ball_screen_is_reported_as_pick_and_roll_at_the_closest_moment():
    trk, _, _ = pnr_scene()
    acts = detect_actions(view_of(trk), CFG)
    p = of_type(acts, "pick_and_roll")
    assert len(p) == 1
    assert (p["player_id"].iloc[0], p["other_id"].iloc[0]) == ("o0", "o1")
    assert abs(p["t"].iloc[0] - 1.5) <= 0.2  # BH passes y = 0 (the screener) at 1.5 s
    assert of_type(acts, "cut").empty


def test_video_possession_view_resamples_and_puts_the_ball_with_the_holder():
    t = np.round(np.arange(0, 3.0, 0.1), 4)  # 10 Hz video rate
    rows = []
    for k, ti in enumerate(t):
        for team, side in (("team_light", 1.0), ("team_dark", -1.0)):
            for j, name in enumerate("ABCDE"):
                rows.append((3 * k, ti, f"{team}:{name}", team, -(3.0 + j) * side, float(j), 7, 0))
    rep = pd.DataFrame(
        rows, columns=["frame", "t", "player", "team_id", "x", "y", "possession_id", "part"]
    )
    hold = pd.DataFrame(
        {
            "frame": 3 * np.arange(len(t)),
            "t": t,
            "state": "held",
            "player": "team_light:A",
            "possession_id": 7,
            "part": 0,
        }
    )
    poss = pd.Series(
        {"possession_id": 7, "offense": "team_light", "defense": "team_dark", "side": -1}
    )
    v = possession_view(rep, hold, poss, NBA, "g")
    assert len(v.off_ids) == 5 and len(v.def_ids) == 5
    assert np.nanmin(v.off[..., 0]) > 0  # offense attacks -x, normalized to +x
    assert abs(np.diff(v.t).mean() - 1 / 25) < 1e-6
    assert np.allclose(v.ball[:, :2], v.off[:, 0], equal_nan=True)  # ball with A


def test_video_view_of_two_live_stretches_sharing_a_boundary_frame():
    rows = []
    for part, ts in (
        (0, np.round(np.arange(0, 1.51, 0.1), 4)),
        (1, np.round(np.arange(1.5, 3.0, 0.1), 4)),
    ):
        for ti in ts:
            for team, side in (("team_light", 1.0), ("team_dark", -1.0)):
                for j, name in enumerate("ABCDE"):
                    rows.append(
                        (
                            int(ti * 30),
                            ti,
                            f"{team}:{name}",
                            team,
                            -(3.0 + j) * side,
                            float(j),
                            7,
                            part,
                        )
                    )
    rep = pd.DataFrame(
        rows, columns=["frame", "t", "player", "team_id", "x", "y", "possession_id", "part"]
    )
    hold = rep[rep["player"] == "team_light:A"][["frame", "t", "possession_id", "part"]].assign(
        state="held", player="team_light:A"
    )
    poss = pd.Series(
        {"possession_id": 7, "offense": "team_light", "defense": "team_dark", "side": -1}
    )
    v = possession_view(rep, hold, poss, NBA, "g")
    assert len(np.unique(v.frames)) == len(v.frames)
    assert np.allclose(v.ball[:, :2], v.off[:, 0], equal_nan=True)
