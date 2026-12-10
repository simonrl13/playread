from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from playread.court import NBA
from playread.plays.defense import MatchingConfig, guard_of, match_defenders
from playread.plays.possessions import (
    DefenseSetConfig,
    PossessionConfig,
    classify_possessions,
    defenders_back,
    defense_set_index,
    gain_index,
    infer_attack_sides,
    live_coverage,
    transition_rates,
)
from playread.plays.screens import ScreenConfig, detect_screens
from playread.plays.view import ball_holder, build_view, speeds
from tests.synthetic import follow, line, make_tracking, pnr_scene, still


def view_of(trk, attack_side=1):
    return build_view(
        trk,
        offense_team="O",
        defense_team="D",
        start_frame=int(trk["frame"].min()),
        end_frame=int(trk["frame"].max()),
        attack_side=attack_side,
        spec=NBA,
    )


# --- view / kinematics / ball control --------------------------------------------------


def test_view_normalizes_attack_side():
    trk, _, _ = pnr_scene()
    v_pos = view_of(trk)
    trk_flip, _, _ = pnr_scene()
    trk_flip["x"], trk_flip["y"] = -trk_flip["x"], -trk_flip["y"]  # raw: attacking -x
    v_neg = view_of(trk_flip, attack_side=-1)
    assert np.allclose(v_pos.off, v_neg.off) and np.allclose(v_pos.ball, v_neg.ball)
    assert v_pos.rim == pytest.approx(NBA.rim(1))
    assert v_pos.coverage == pytest.approx(1.0)


def test_speeds():
    trk, _, _ = pnr_scene()
    v = view_of(trk)
    sp = speeds(v.off, v.t, smooth=5)
    i = v.off_ids.index("o0")
    assert np.median(sp[:, i]) == pytest.approx(2.0, abs=0.05)
    assert sp[:, v.off_ids.index("o1")].max() == pytest.approx(0.0, abs=1e-9)


def test_ball_holder_is_ball_handler():
    trk, _, _ = pnr_scene()
    v = view_of(trk)
    team, idx = ball_holder(v, max_dist=1.0, max_ball_z=2.5)
    assert (team == "off").all()
    assert set(idx) == {v.off_ids.index("o0")}


def test_ball_in_flight_has_no_holder():
    trk, _, _ = pnr_scene()
    trk.loc[trk["entity_id"] == "ball", "z"] = 3.5
    team, _ = ball_holder(view_of(trk), max_dist=1.0, max_ball_z=2.5)
    assert (team == "").all()


# --- defender matching -------------------------------------------------------------------


def test_defenders_matched_to_their_men():
    trk, _, _ = pnr_scene()
    v = view_of(trk)
    assign = match_defenders(v, MatchingConfig())
    g = guard_of(assign, len(v.off_ids))
    early = 5  # before the screen, everyone is with his man
    for o, d in (("o0", "d0"), ("o1", "d1"), ("o2", "d2"), ("o3", "d3"), ("o4", "d4")):
        assert v.def_ids[g[early, v.off_ids.index(o)]] == d


def test_rolling_mode_removes_flicker():
    from playread.plays.defense import _rolling_mode

    a = np.array([[0], [0], [1], [0], [0], [0]])
    assert _rolling_mode(a, 3, 2)[:, 0].tolist() == [0, 0, 0, 0, 0, 0]


# --- screens -------------------------------------------------------------------------------


def test_detects_single_ball_screen():
    trk, _, _ = pnr_scene()
    v = view_of(trk)
    sc = detect_screens(v, ScreenConfig())
    assert len(sc) == 1
    s = sc.iloc[0]
    assert (s.screener_id, s.screenee_id) == ("o1", "o0")
    assert (s.screenee_def_id, s.screener_def_id) == ("d0", "d1")
    assert bool(s.on_ball)
    assert s.t == pytest.approx(1.5, abs=0.2)  # BH passes y=0 at t=1.5 s
    assert (s.x, s.y) == pytest.approx((4.8, 0.0))
    assert s.side == "middle"
    assert s.dist_to_rim == pytest.approx(NBA.rim(1)[0] - 4.8)


def test_no_screen_when_screener_moves():
    trk, _, _ = pnr_scene(screener_speed=3.0)
    assert len(detect_screens(view_of(trk), ScreenConfig())) == 0


def test_no_screen_when_ball_handler_far_from_screener():
    trk, _, _ = pnr_scene(bh_x=0.5)  # passes 4.3 m away
    assert len(detect_screens(view_of(trk), ScreenConfig())) == 0


def test_off_ball_screen_is_not_on_ball():
    trk, off, _ = pnr_scene()
    # Give the ball to o4 (standing on the wing) instead of the cutter o0.
    ball = trk["entity_id"] == "ball"
    trk.loc[ball, ["x", "y"]] = [2.0, -6.0]
    sc = detect_screens(view_of(trk), ScreenConfig())
    assert len(sc) == 1 and not bool(sc.iloc[0].on_ball)


def test_screen_side_from_offense_view():
    trk, _, _ = pnr_scene()
    o1 = trk["entity_id"] == "o1"
    trk.loc[o1, "y"] = 3.5  # screener on the offense's left (+y) ...
    bh = trk["entity_id"].isin(["o0", "d0", "ball"])
    trk.loc[bh, "y"] = trk.loc[bh, "y"] + 3.5  # ... and the action shifted with it
    sc = detect_screens(view_of(trk), ScreenConfig())
    assert sc.iloc[0].side == "left"


# --- possessions -------------------------------------------------------------------------


def possession_row(trk, terminal_frame, **kw):
    row = {
        "game_id": "g",
        "possession_id": 0,
        "period": 1,
        "offense_team_id": "O",
        "defense_team_id": "D",
        "start_reason": "def_rebound",
        "end_reason": "missed_fg",
        "terminal_type": "fga",
        "terminal_player_id": "o0",
        "start_frame": int(trk["frame"].min()),
        "terminal_frame": terminal_frame,
        "end_frame": int(trk["frame"].max()),
    }
    row.update(kw)
    return pd.DataFrame([row]).astype(
        {"start_frame": "Int64", "terminal_frame": "Int64", "end_frame": "Int64"}
    )


def fast_break(attack_side=1):
    """o0 gets the ball at frame 25 (t=1 s) in the backcourt, layup at t=4 s;
    four defenders still trailing behind the ball."""
    o0 = line((-8.0, 0.0), (11.5, 0.0), 1.0, 4.0)
    offense = {f"o{i}": still(-9.0 + i, 3.0) for i in range(1, 5)} | {"o0": o0}
    defense = {f"d{i}": still(-6.0, -3.0 + i) for i in range(4)} | {"d4": still(12.3, 0.5)}

    def ball(t):
        return (-8.0, -1.5, 1.0) if t < 1.0 else (*o0(t), 1.0)  # loose until t=1

    return make_tracking(offense, defense, ball, 5.0, attack_side=attack_side)


def test_gain_and_defenders_back():
    trk = fast_break()
    v = view_of(trk)
    assert v.frames[gain_index(v, PossessionConfig().ball_control)] == 25
    i = v.index_of(100)  # t = 4 s, at the rim
    assert defenders_back(v, i) == 1  # only d4 is between the ball and the basket


def test_fast_break_is_transition():
    trk = fast_break()
    poss, screens = classify_possessions(
        trk, possession_row(trk, 100), NBA, PossessionConfig(), ScreenConfig()
    )
    r = poss.iloc[0]
    assert r.possession_type == "transition"
    assert r.time_to_action == pytest.approx(3.0, abs=0.05)
    assert r.gain_frame == 25
    assert len(screens) == 0  # screens are not searched in transition


def set_entity(trk, eid, pos):
    """Replace an entity's trajectory (normalized coordinates, attack side +1)."""
    trk = trk.copy()
    m = trk["entity_id"] == eid
    xy = np.array([pos(t) for t in trk.loc[m, "t"]])
    trk.loc[m, "x"], trk.loc[m, "y"] = xy[:, 0], xy[:, 1]
    return trk


def hold_last_frame(trk, seconds):
    """Extend a scene by repeating its last frame (everyone still, clock running)."""
    last = trk[trk["frame"] == trk["frame"].max()]
    extra = []
    for k in range(1, int(seconds * 25) + 1):
        f = last.copy()
        f["frame"] += k
        f["t"] += k / 25
        f["game_clock"] -= k / 25
        extra.append(f)
    return pd.concat([trk, *extra], ignore_index=True)


def classify(trk, cfg=None, **row):
    term = row.pop("terminal_frame", int(trk["frame"].max()))
    return classify_possessions(
        trk, possession_row(trk, term, **row), NBA, cfg or PossessionConfig(), ScreenConfig()
    )


def test_defense_set_index():
    trk, _, _ = pnr_scene(duration=4.0)
    v = view_of(trk)
    # d4 at (3.5, -5) is 10.5 m from the rim: outside the 3pt arc + 2 m -> never set
    assert defense_set_index(v, NBA, DefenseSetConfig()) is None
    # d4 runs back from the backcourt and stops inside the arc at t=2
    trk = set_entity(trk, "d4", line((-6.0, -5.0), (7.0, -4.0), 0.0, 2.0))
    v = view_of(trk)
    i = defense_set_index(v, NBA, DefenseSetConfig())
    assert i is not None and 1.6 <= v.t[i] <= 2.4  # inside the arc, mean speed < 1.5 m/s
    assert defense_set_index(v, NBA, DefenseSetConfig(hold_s=5.0)) is None


def test_ball_screen_before_defense_set_is_early_offense():
    trk, _, _ = pnr_scene(duration=3.0)  # ball screen at t=1.5
    trk = set_entity(trk, "d4", line((-6.0, -5.0), (7.0, -4.0), 0.0, 2.5))  # set at ~2.5 s
    poss, screens = classify(hold_last_frame(trk, 5.0))
    r = poss.iloc[0]
    assert 1.8 <= r.defense_set_time <= 2.6
    assert r.possession_type == "early_offense"
    assert len(screens) == 1 and screens.iloc[0].possession_type == "early_offense"
    assert screens.iloc[0].elapsed == pytest.approx(1.5, abs=0.2)


def test_ball_screen_after_defense_set_is_halfcourt():
    trk, _, _ = pnr_scene(duration=3.0)
    trk = set_entity(trk, "d4", still(7.0, -4.0))  # defense set from the start
    poss, screens = classify(hold_last_frame(trk, 5.0))
    assert poss.iloc[0].defense_set_time == pytest.approx(0.0, abs=0.1)
    assert poss.iloc[0].possession_type == "halfcourt"
    assert len(screens) == 1 and screens.iloc[0].possession_type == "halfcourt"


def test_off_ball_screen_does_not_make_early_offense():
    trk, _, _ = pnr_scene(duration=3.0)
    trk = set_entity(trk, "d4", line((-6.0, -5.0), (7.0, -4.0), 0.0, 2.5))
    ball = trk["entity_id"] == "ball"
    trk.loc[ball, ["x", "y"]] = [2.0, -6.0]  # o4 keeps the ball: the screen is off-ball
    poss, _ = classify(hold_last_frame(trk, 5.0))
    assert poss.iloc[0].possession_type == "halfcourt"


def test_layup_against_set_defense_is_not_transition():
    """Regression (p133): all 5 defenders set, layup ~5 s later. The ball at the rim must
    not make every defender count as 'not back'."""
    trk, _, _ = pnr_scene(duration=3.0)
    trk = set_entity(trk, "d4", still(7.0, -4.0))
    trk = set_entity(trk, "o0", line((4.0, 3.0), (12.0, 0.3), 0.0, 3.0))
    trk.loc[trk["entity_id"] == "ball", ["x", "y"]] = trk.loc[
        trk["entity_id"] == "o0", ["x", "y"]
    ].to_numpy()
    poss, _ = classify(hold_last_frame(trk, 2.0))
    assert poss.iloc[0].possession_type == "halfcourt"


def test_numbers_advantage_must_be_used():
    """Ball held across half court with 1 defender back vs 2 attackers, defense recovers
    (set at ~3 s) and the shot comes 10 s later: transition only under the literal rule."""
    o0 = line((-6.0, 0.0), (3.0, 0.0), 0.0, 1.5)
    offense = {"o0": o0, "o1": still(5.0, 4.0)} | {f"o{i}": still(-8.0, i) for i in range(2, 5)}
    defense = {"d0": still(9.0, 0.0)} | {
        f"d{i}": line((-7.0, -3.0 + i), (8.0, -3.0 + i), 0.5, 3.0) for i in range(1, 5)
    }
    trk = make_tracking(offense, defense, follow(o0), 3.5)
    trk = hold_last_frame(trk, 10.0)
    poss, _ = classify(trk)
    r = poss.iloc[0]
    assert r.defenders_back == 1 and r.attackers_ahead == 2
    assert r.defense_set_time == pytest.approx(3.0, abs=0.3)
    assert r.possession_type == "halfcourt"
    cfg = PossessionConfig()
    literal = replace(
        cfg,
        transition=replace(
            cfg.transition, attackers_at_least_defenders=False, max_action_after_crossing_s=None
        ),
    )
    assert classify(trk, literal)[0].iloc[0].possession_type == "transition"


def test_four_back_against_three_attackers_is_not_numbers():
    o0 = line((-6.0, 0.0), (3.0, 0.0), 0.0, 1.5)
    offense = {"o0": o0, "o1": still(5.0, 4.0), "o2": still(6.0, -4.0)} | {
        f"o{i}": still(-8.0, i) for i in range(3, 5)
    }
    defense = {f"d{i}": still(8.0, -3.0 + 2 * i) for i in range(4)} | {
        "d4": line((-7.0, 0.0), (6.0, 0.0), 0.5, 3.0)
    }
    trk = make_tracking(offense, defense, follow(o0), 3.5)
    cfg = PossessionConfig()
    quick = replace(cfg, transition=replace(cfg.transition, max_action_after_crossing_s=None))
    r = classify(hold_last_frame(trk, 10.0), quick)[0].iloc[0]
    assert (r.defenders_back, r.attackers_ahead) == (4, 3)
    assert r.possession_type == "halfcourt"


def test_turnover_before_half_court_is_backcourt():
    o0 = line((-10.0, 0.0), (-4.0, 0.0), 0.0, 2.0)
    offense = {"o0": o0} | {f"o{i}": still(4.0, -4.0 + 2 * i) for i in range(1, 5)}
    defense = {f"d{i}": still(-5.0 + i, -2.0 + i) for i in range(5)}
    trk = make_tracking(offense, defense, follow(o0), 2.0)
    poss, _ = classify(trk, terminal_frame=40, terminal_type="turnover")  # stolen at x=-5
    assert poss.iloc[0].possession_type == "backcourt"
    r = transition_rates(poss)
    assert r.iloc[0]["classified"] == 0 and r.iloc[0]["excluded"] == 1


def test_infer_attack_side_negative():
    trk = fast_break(attack_side=-1)
    sides = infer_attack_sides(trk, possession_row(trk, 100))
    assert sides.iloc[0] == -1
    poss, _ = classify_possessions(
        trk, possession_row(trk, 100), NBA, PossessionConfig(), ScreenConfig()
    )
    assert poss.iloc[0].possession_type == "transition"


def test_missing_frames_make_possession_unknown():
    trk = fast_break()
    trk = trk[~trk["frame"].between(40, 80)]  # 1.6 s hole during live play
    poss, _ = classify_possessions(
        trk, possession_row(trk, 100), NBA, PossessionConfig(), ScreenConfig()
    )
    assert poss.iloc[0].possession_type == "unknown"


def test_live_coverage_ignores_stopped_clock():
    trk = fast_break()
    trk["game_clock"] = 600.0  # clock stopped the whole time (e.g. inbound): wall time used
    v = view_of(trk)
    assert live_coverage(v, 0, len(v.frames) - 1) == pytest.approx(1.0)


def test_transition_rates():
    poss = pd.DataFrame(
        {
            "offense_team_id": ["A"] * 5 + ["B"] * 2,
            "possession_type": [
                "transition",
                "halfcourt",
                "early_offense",
                "halfcourt",
                "unknown",
                "transition",
                "other",
            ],
        }
    )
    r = transition_rates(poss).set_index("offense_team_id")
    assert r.loc["A", "transition_rate"] == pytest.approx(0.25)
    assert r.loc["A", "excluded"] == 1
    assert r.loc["B", "transition_rate"] == pytest.approx(1.0)


def test_follow_helper():
    assert follow(still(1.0, 2.0))(0.0) == (1.0, 2.0, 1.0)
    assert make_tracking({}, {}, lambda t: (0, 0, 0), 0.04)["frame"].nunique() == 2


def test_catch_after_screen_is_off_ball():
    trk, off, _ = pnr_scene()
    ball = trk["entity_id"] == "ball"
    before_catch = ball & (trk["t"] < 1.7)  # screen at t=1.5, catch at 1.7
    trk.loc[before_catch, ["x", "y"]] = [2.0, -6.0]  # o4 holds it until then
    sc = detect_screens(view_of(trk), ScreenConfig())
    assert len(sc) == 1 and not bool(sc.iloc[0].on_ball)


def test_no_screen_while_clock_stopped():
    trk, _, _ = pnr_scene()
    trk["game_clock"] = 600.0
    assert len(detect_screens(view_of(trk), ScreenConfig())) == 0


def test_no_screen_under_the_rim():
    trk, _, _ = pnr_scene()
    players = trk["entity_id"] != "ball"
    trk.loc[:, "x"] = trk["x"] + 5.7  # screener now 2.2 m from the rim
    assert players.any()
    assert len(detect_screens(view_of(trk), ScreenConfig())) == 0


def test_catch_just_before_screen_is_off_ball():
    trk, _, _ = pnr_scene()
    ball = trk["entity_id"] == "ball"
    trk.loc[ball & (trk["t"] < 1.4), ["x", "y"]] = [2.0, -6.0]  # caught 0.1 s before t0
    sc = detect_screens(view_of(trk), ScreenConfig())
    assert len(sc) == 1 and not bool(sc.iloc[0].on_ball)
