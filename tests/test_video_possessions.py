"""Milestones 1 and 2: scorebug reading, possessions from the clock, ids, holder, gate."""

# ruff: noqa: E402
import numpy as np
import pandas as pd
import pytest

from tests import CV_SKIP

pytest.importorskip("cv2", reason=CV_SKIP)
pytest.importorskip("supervision", reason=CV_SKIP)

from playread.config import load_config
from playread.cv.appearance import jersey_reading
from playread.cv.hidden_feet import feet_from_head, height_factor
from playread.cv.overlay import overlay_flags
from playread.cv.possessions import VideoPossessionConfig, gate_summary
from playread.cv.scorebug import clean_score, digit_glyphs, read_number
from playread.cv.teams import second_colour, teams_from_jersey
from playread.tracking.ball_path import BallPathConfig, forward_backward, holder_table
from playread.tracking.clock_possessions import (
    ClockPossessionConfig,
    attach_points,
    possessions_from_clock,
    shot_clock_resets,
    shot_clock_starts,
)
from playread.tracking.damage import Damage, damage_possession, holder_ball, match_events
from playread.tracking.lineup import LineupConfig, best_paths, possession_lineups
from playread.tracking.repair import RepairConfig, repair_track
from playread.tracking.stitch import split_team_switches
from playread.tracking.usable import UsableConfig, usable_table


def test_config_file_loads():
    cfg = load_config(VideoPossessionConfig, "possessions_video")
    assert (cfg.usable.min_attackers, cfg.usable.min_share) == (4, 0.8)  # the agreed gate


# --- scorebug ---------------------------------------------------------------------------


def _shot_crop(n_bars):
    img = np.zeros((28, 42, 3), np.uint8)
    img[..., 2] = 200  # red plate
    for k in range(n_bars):
        img[7:22, 10 + 12 * k : 15 + 12 * k] = 255
    return img


def test_scorebug_digits_blank_and_hidden():
    glyphs = np.array(digit_glyphs(_shot_crop(1), "shot"))
    assert len(glyphs) == 1
    lab = np.array([1])
    assert read_number(_shot_crop(2), "shot", glyphs, lab) == 11
    assert read_number(_shot_crop(0), "shot", glyphs, lab) == -1
    assert np.isnan(read_number(np.zeros((28, 42, 3), np.uint8), "shot", glyphs, lab))


def test_clean_score_ignores_misreads_and_never_goes_down():
    r = np.array([0, 0, 0, 2, 2, 8, 2, 2, np.nan, 5, 5, 1, 1, 5, 5], float)
    out = clean_score(r, np.arange(len(r)) * 0.25)
    assert list(out) == [0, 0, 0, 2, 2, 2, 2, 2, 2, 5, 5, 5, 5, 5, 5]


# --- possessions ------------------------------------------------------------------------


def _clock_game():
    """60 s of live play: A attacks +x, then B attacks -x from t = 20, A again from t = 40
    with a second 24 (offensive rebound and a foul) at t = 50."""
    t = np.arange(0, 60, 0.25)
    start = np.select([t < 20, t < 40, t < 50], [0, 20, 40], 50)
    reads = pd.DataFrame({"t": t, "shot": np.maximum(24 - np.floor(t - start), 0)})
    side = np.where((t >= 22) & (t < 42), -1, 1)
    tr = pd.DataFrame(
        [dict(frame=i, t=tt, x=s * 8.0) for i, (tt, s) in enumerate(zip(t, side, strict=True))]
    )
    runs = pd.DataFrame({"t0": [0.0], "t1": [60.0], "period": [1]})
    attacks = pd.DataFrame({"team_id": ["A", "B"], "half": [1, 1], "side": [1, -1]})
    return reads, tr, runs, attacks


def test_possessions_from_shot_clock_and_side():
    reads, tr, runs, attacks = _clock_game()
    assert list(shot_clock_resets(reads, ClockPossessionConfig())["value"]) == [24, 24, 24]
    p = possessions_from_clock(reads, tr, runs, attacks, ClockPossessionConfig())
    assert list(p["offense"]) == ["A", "B", "A"]
    assert list(p["defense"]) == ["B", "A", "B"]
    assert p["t0"].tolist() == pytest.approx([0, 20, 40])
    assert p["n_resets"].tolist() == [0, 0, 1]


def _dead_ball_game():
    """A attacks +x until the clock stops at 15; the shot clock is reset to 24 during the
    stop, stands there until B's throw-in is touched at 17.5, and B's players are back in
    their half only at 26."""
    t = np.arange(0, 60, 0.25)
    shot = np.where(t < 15, 24 - np.floor(t), np.where(t < 17.5, 24, 24 - np.floor(t - 16.5)))
    reads = pd.DataFrame({"t": t, "shot": np.maximum(shot, 0)})
    side = np.where(t < 26, 1, -1)
    tr = pd.DataFrame(
        [dict(frame=i, t=tt, x=s * 8.0) for i, (tt, s) in enumerate(zip(t, side, strict=True))]
    )
    runs = pd.DataFrame({"t0": [0.0, 16.0], "t1": [15.0, 60.0], "period": [1, 1]})
    attacks = pd.DataFrame({"team_id": ["A", "B"], "half": [1, 1], "side": [1, -1]})
    return reads, tr, runs, attacks


def test_side_change_ends_where_the_shot_clock_started():
    reads, tr, runs, attacks = _dead_ball_game()
    assert shot_clock_starts(reads, ClockPossessionConfig()).tolist() == [1.0, 15.0, 17.5]
    p = possessions_from_clock(reads, tr, runs, attacks, ClockPossessionConfig())
    assert list(p["offense"]) == ["A", "B"]
    # 16-17.5 is too short to keep, so A ended when the clock stopped; B starts on crossing
    assert p["t1"].iloc[0] == pytest.approx(15.0)
    assert p["t0"].iloc[1] == pytest.approx(26.0)
    off = possessions_from_clock(reads, tr, runs, attacks, ClockPossessionConfig(side_back_s=0))
    assert off["t1"].iloc[0] == pytest.approx(26.0)  # old rule: A kept the ball until then


def test_misread_shot_clock_is_not_a_reset():
    reads, tr, runs, attacks = _clock_game()
    reads.loc[40, "shot"] = 24.0  # one wrong sample
    p = possessions_from_clock(reads, tr, runs, attacks, ClockPossessionConfig())
    assert len(p) == 3


def test_points_go_to_the_scoring_team_despite_the_late_graphic():
    reads, tr, runs, attacks = _clock_game()
    cfg = ClockPossessionConfig()
    p = possessions_from_clock(reads, tr, runs, attacks, cfg)
    ev = pd.DataFrame({"t": [24.0, 45.0], "team": ["A", "B"], "points": [2, 3]})
    p, ev = attach_points(p, ev, cfg)
    assert p["points"].tolist() == [2, 3, 0]
    assert ev["direct"].all()


# --- ids --------------------------------------------------------------------------------


def test_best_paths_prefers_total_coverage_over_the_greedy_choice():
    gain = np.array([5.0, 4.0, 4.0])  # 0 -> 1 or 0 -> 2; 2 alone is worth less than linked
    link = np.full((3, 3), np.inf)
    link[0, 1], link[0, 2] = 0.1, 0.5
    paths = best_paths(gain, link, 1)
    assert paths == [[0, 1]]
    assert sorted(map(tuple, best_paths(gain, link, 2))) == [(0, 1), (2,)]


def test_lineup_joins_fragments_and_keeps_players_apart():
    rows = []
    for f in range(100):
        t = f / 10
        for k in range(3):
            if k == 0 and 40 <= f < 70:  # hidden for 3 s
                continue
            eid = "late" if k == 0 and f >= 70 else f"p{k}"
            rows.append(dict(frame=f, t=t, entity_id=eid, team_id="A", x=0.3 * t, y=4.0 * k))
    poss = pd.DataFrame({"possession_id": [7], "parts": [[(0.0, 10.0)]]})
    out = possession_lineups(pd.DataFrame(rows), poss, LineupConfig())
    who = out.groupby("entity_id")["player"].unique()
    assert who["p0"].tolist() == who["late"].tolist()
    assert out["player"].nunique() == 3
    assert not out.duplicated(["frame", "player"]).any()


def test_repair_fills_short_gaps_only():
    t = np.arange(100) / 10
    xy = np.column_stack([t, np.zeros(100)])
    xy[20:30] = np.nan  # 1 s
    xy[50:80] = np.nan  # 3 s
    out, guess = repair_track(t, xy, RepairConfig())
    assert guess[20:30].all() and guess.sum() == 10
    assert out[25, 0] == pytest.approx(2.5, abs=0.05)
    assert np.isnan(out[50:80]).all()


def test_split_by_weight_ignores_covered_readings():
    d = pd.DataFrame(
        dict(seg_id=0, track_id=1, frame=range(60), team=[0] * 20 + [1] * 20 + [0] * 20)
    )
    assert split_team_switches(d, 7)["track_id"].nunique() == 3
    d["team_weight"] = [1.0] * 20 + [0.01] * 20 + [1.0] * 20
    d.loc[[25, 30, 35], ["team", "team_weight"]] = [0, 1.0]
    assert split_team_switches(d, 7)["track_id"].nunique() == 1


# --- jersey and overlay -----------------------------------------------------------------


def test_jersey_reading_leaves_out_the_player_in_front():
    import cv2

    img = np.full((200, 200, 3), 120, np.uint8)
    img[20:120, 50:100] = 255  # white player
    img[20:150, 75:125] = 10  # black player in front, covering the right half
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    a, b = np.array([50, 20, 100, 120.0]), np.array([75, 20, 125, 150.0])
    vis, white, black, _ = jersey_reading(lab, a, b[None])
    assert vis < 0.6 and white > 0.95 and black == 0
    label, w = teams_from_jersey([vis, 1.0, 0.0], [white, 0.0, np.nan], [black, 1.0, np.nan])
    assert label.tolist() == [0, 1, -1] and w[0] < w[1] and w[2] == 0


def test_red_second_team_is_found_and_split_from_white():
    # white team (white shirts) against red shirts with white numbers; nobody wears black
    white = np.array([0.6, 0.5, 0.15, 0.1, 0.12])
    black = np.array([0.0, 0.05, 0.02, 0.0, 0.03])
    red = np.array([0.0, 0.0, 0.5, 0.6, 0.55])
    assert second_colour(white, {"black": black, "red": red}) == "red"
    label, w = teams_from_jersey(np.ones(5), white, red)
    assert label.tolist() == [0, 0, 1, 1, 1] and w[2:].min() > 0.3
    # with the black column the red players got a weak vote and the 0.15 one the white label
    old, w_old = teams_from_jersey(np.ones(5), white, black)
    assert old[2] == 0 and w_old[3:].max() <= 0.1
    # a black second team stays black
    assert second_colour(white, {"black": np.array([0, 0, 0.6, 0.5, 0.7]), "red": red / 5}) == (
        "black"
    )


def test_feet_only_keeps_players_cut_by_the_side():
    boxes = np.array([[0, 100, 40, 300], [500, 400, 560, 720], [300, 300, 350, 500.0]])
    ov = np.array([[280, 450, 400, 600.0]])
    _, strict = overlay_flags(boxes, ov, (1280, 720))
    _, feet = overlay_flags(boxes, ov, (1280, 720), feet_only=True)
    assert strict.tolist() == [True, True, True]
    assert feet.tolist() == [False, True, True]


# --- ball holder ------------------------------------------------------------------------


def _holder_scene(seen):
    fr = pd.DataFrame({"frame": range(0, 180, 3), "t": np.arange(60) / 10})
    boxes = pd.DataFrame(
        [
            dict(frame=f, player=p, x0=x, y0=100, x1=x + 40, y1=220)
            for f in fr["frame"]
            for p, x in (("A:A", 100), ("A:B", 400))
        ]
    )
    balls = []
    for f in seen:
        x = 120 if f < 80 else 250 if f < 90 else 420
        balls.append(dict(frame=f, conf=0.6, x0=x - 5, y0=150, x1=x + 5, y1=160))
    cols = ["frame", "conf", "x0", "y0", "x1", "y1"]
    return holder_table(boxes, pd.DataFrame(balls, columns=cols), fr, BallPathConfig())


def test_holder_bridges_short_gaps_and_follows_a_pass():
    h = _holder_scene([f for f in range(180) if not 30 <= f < 45]).set_index("frame")
    assert h["state"][36] == "held" and h["player"][36] == "A:A"
    assert h["player"][150] == "A:B"
    assert h["state"][84] == "air"


def test_holder_is_unknown_without_a_ball():
    assert (_holder_scene([])["state"] == "unknown").all()


def test_ball_at_somebody_else_is_not_a_pass():
    fr = pd.DataFrame({"frame": range(0, 60, 3), "t": np.arange(20) / 10})
    box = dict(y0=100, x1=140, y1=220)
    boxes = pd.DataFrame([dict(frame=f, player="A:A", x0=100, **box) for f in fr["frame"]])
    other = pd.DataFrame([dict(frame=f, x0=400, y0=100, x1=440, y1=220) for f in fr["frame"]])
    ball = pd.DataFrame(
        [dict(frame=f, conf=0.6, x0=415, y0=150, x1=425, y1=160) for f in fr["frame"]]
    )
    cfg = BallPathConfig()
    assert (holder_table(boxes, ball, fr, cfg)["state"] == "air").all()
    assert (holder_table(boxes, ball, fr, cfg, other)["state"] == "other").all()


def test_hidden_feet_from_the_head():
    # camera 10 m up and 20 m away, looking at the court center; people 1.9 m tall
    f, cam = 1000.0, np.array([0.0, -20.0, 10.0])
    fwd = -cam / np.linalg.norm(cam)
    right, up = np.array([1.0, 0, 0]), np.cross([1.0, 0, 0], fwd)
    R = np.stack([right, -up, fwd])
    K = np.array([[f, 0, 640], [0, f, 360], [0, 0, 1]])

    def see(p):
        q = K @ R @ (np.asarray(p, float) - cam)
        return q[:2] / q[2]

    P = K @ R
    h_img = np.column_stack([P[:, 0], P[:, 1], -P @ cam])  # court (x, y, 1) -> image
    spots = np.array([[-5, 3], [0, 0], [4, -4], [6, 5], [2, -6.0]])
    boxes = []
    for x, y in spots:
        foot, head = see([x, y, 0]), see([x, y, 1.9])
        boxes.append([foot[0] - 20, head[1], foot[0] + 20, foot[1]])
    boxes = np.array(boxes)
    inv = np.repeat(np.linalg.inv(h_img)[None], len(spots), 0)
    k = height_factor(inv, boxes)
    cut = boxes.copy()
    cut[:, 3] -= 40  # feet hidden
    assert np.linalg.norm(feet_from_head(inv, cut, k) - spots, axis=1).max() < 0.5


def test_forward_backward_gives_probabilities():
    p = forward_backward(np.random.default_rng(0).normal(size=(50, 6)), 0.1, BallPathConfig())
    assert np.allclose(p.sum(axis=1), 1) and (p >= 0).all()


# --- gate -------------------------------------------------------------------------------


@pytest.mark.parametrize(("n_tracked", "known", "usable"), [(4, 0.9, 1), (3, 1.0, 0), (5, 0.7, 0)])
def test_usable_needs_attackers_and_ball(n_tracked, known, usable):
    fr = pd.DataFrame({"frame": range(100), "t": np.arange(100) / 10})
    rows = [
        dict(possession_id=0, player=f"A:{k}", team_id="A", frame=f, t=f / 10, x=8.0)
        for f in range(100)
        for k in range(n_tracked)
    ]
    state = np.where(np.arange(100) < known * 100, "held", "unknown")
    hold = pd.DataFrame({"frame": range(100), "state": state, "player": "A:0"})
    poss = pd.DataFrame(
        {"possession_id": [0], "offense": ["A"], "side": [1], "parts": [[(0.0, 10.0)]]}
    )
    u = usable_table(pd.DataFrame(rows), hold, poss, fr, UsableConfig())
    g = gate_summary(u)
    assert g.loc["A", "half_court"] == 1 and g.loc["A", "usable"] == usable


# --- damage test ------------------------------------------------------------------------


def _clean_possession():
    rows = []
    for f in range(250):
        for k in range(4):
            team = "A" if k < 2 else "B"
            rows.append(dict(frame=f, t=f / 25, entity_id=f"p{k}", team_id=team, x=k, y=f / 50))
        rows.append(dict(frame=f, t=f / 25, entity_id="ball", team_id="ball", x=0.2, y=f / 50))
    return holder_ball(pd.DataFrame(rows).assign(z=1.0))


def test_damage_does_what_it_says():
    p, rng = _clean_possession(), np.random.default_rng(0)
    same = damage_possession(p, Damage(), rng)
    assert len(same) == len(p)
    ball = same[same["entity_id"] == "ball"]
    assert (ball["x"] == 0).all()  # on its holder
    lost = damage_possession(p, Damage(missing=0.2), rng)
    share = 1 - (lost["entity_id"] != "ball").sum() / 1000
    assert 0.15 < share < 0.35
    fixed = damage_possession(p, Damage(missing=0.2), np.random.default_rng(1), RepairConfig())
    raw = damage_possession(p, Damage(missing=0.2), np.random.default_rng(1))
    assert len(fixed) > len(raw)
    hidden = damage_possession(p, Damage(holder_unknown=0.4), rng)
    assert (hidden["entity_id"] == "ball").sum() < 200


def test_match_events_is_one_to_one():
    a, b = pd.DataFrame({"t": [1.0, 2.0]}), pd.DataFrame({"t": [1.1]})
    assert match_events(a, b, 1.5) == 1
