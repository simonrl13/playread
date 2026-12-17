"""Stitching, ball holder, segments/replays: offline logic on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from playread.tracking.ball import (
    AIR,
    HELD,
    UNKNOWN,
    BallHolderConfig,
    holder_candidates,
    smooth_holders,
)
from playread.tracking.stitch import StitchConfig, interpolate_gaps, stitch
from tests import CV_SKIP

FPS = 30.0


def _track(tid, t0, t1, x0, vx, team=0, seg=0, y=0.0):
    t = np.arange(t0, t1, 1 / FPS)
    return pd.DataFrame(
        dict(
            seg_id=seg,
            frame=np.round(t * FPS).astype(int),
            t=t,
            track_id=tid,
            x=x0 + vx * (t - t0),
            y=y,
            team=team,
        )
    )


def test_stitch_links_continuation_and_not_other_team():
    a = _track(1, 0.0, 2.0, 0.0, 2.0)  # runs right at 2 m/s, ends at x=4
    b = _track(2, 2.5, 4.0, 5.0, 2.0)  # resumes where a was heading
    c = _track(3, 2.5, 4.0, 5.0, 2.0, team=1, y=0.2)  # same spot, other team
    out = stitch(pd.concat([a, b, c]), StitchConfig())
    ids = out.groupby("track_id")["stitched_id"].first()
    assert ids[1] == ids[2] and ids[3] != ids[1]


def test_stitch_keeps_tracklets_without_positions():
    a = _track(1, 0.0, 2.0, 0.0, 2.0)
    b = _track(2, 0.0, 2.0, 5.0, 0.0)
    b[["x", "y"]] = np.nan  # e.g. every box truncated by the scorebug
    out = stitch(pd.concat([a, b]), StitchConfig())
    ids = out.groupby("track_id")["stitched_id"].first()
    assert ids[2] == "0_2" and ids[1] != ids[2]


def test_stitch_rejects_far_jump_and_overlap():
    a = _track(1, 0.0, 2.0, 0.0, 0.0)
    far = _track(2, 2.2, 3.0, 8.0, 0.0)
    overlap = _track(3, 1.5, 3.0, 0.0, 0.0)
    out = stitch(pd.concat([a, far, overlap]), StitchConfig())
    assert out["stitched_id"].nunique() == 3


def test_stitch_never_crosses_segments():
    a = _track(1, 0.0, 2.0, 0.0, 0.0, seg=0)
    b = _track(1, 2.2, 3.0, 0.0, 0.0, seg=1)
    out = stitch(pd.concat([a, b]), StitchConfig())
    assert out["stitched_id"].nunique() == 2


def test_interpolate_short_gaps_only():
    rows = pd.DataFrame(
        dict(
            entity_id="p",
            frame=[0, 1, 5, 6, 100],
            t=[0, 1, 5, 6, 100],
            x=[0, 1, 5, 6, 9.0],
            y=0.0,
            conf=1.0,
        )
    )
    out = interpolate_gaps(rows, fps=1.0, max_gap_s=5)
    assert set(out["frame"]) == {0, 1, 2, 3, 4, 5, 6, 100}
    assert out.set_index("frame").loc[3, "x"] == pytest.approx(3.0)
    assert out.set_index("frame").loc[3, "interp"]


def test_holder_candidate_hands_vs_air():
    players = np.array([[100, 100, 140, 200], [300, 100, 340, 200]], float)
    cfg = BallHolderConfig()
    assert holder_candidates(np.array([135, 150, 145, 160.0]), players, cfg) == 0  # at the hip
    assert holder_candidates(np.array([200, 40, 210, 50.0]), players, cfg) == -1  # in the air


def _raw(states, holders):
    t = np.arange(len(states)) / 10.0
    return pd.DataFrame(dict(frame=np.arange(len(states)), t=t, state=states, holder=holders))


def test_smooth_bridges_same_holder_gap_but_not_across_air():
    st = [HELD, UNKNOWN, UNKNOWN, HELD, AIR, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, HELD]
    ho = ["a", None, None, "a", None, None, None, None, None, None, "b"]
    out = smooth_holders(_raw(st, ho), BallHolderConfig(max_gap_s=1.0, hold_s=0.2))
    assert list(out["holder"][:4]) == ["a"] * 4
    assert out["state"][4] == AIR and pd.isna(out["holder"][6])


def test_smooth_removes_flicker():
    st = [HELD] * 7
    ho = ["a", "a", "a", "b", "a", "a", "a"]
    out = smooth_holders(_raw(st, ho), BallHolderConfig(min_run_s=0.2))
    assert set(out["holder"]) == {"a"}


cv2 = pytest.importorskip("cv2", reason=CV_SKIP)
from playread.cv.segments import SegmentConfig, flag_replays, split_segments  # noqa: E402


def test_split_segments_at_cuts_and_long_losses():
    n = 100
    frames = pd.DataFrame(dict(frame=np.arange(n), t=np.arange(n) / 10.0, cut=0.0, how="key"))
    frames.loc[40, "cut"] = 1.0
    frames.loc[70:80, "how"] = "lost"  # 1.1 s drop-out > max_lost_s
    seg = split_segments(frames, SegmentConfig(max_lost_s=0.5, min_len_s=0.5))
    assert seg[0] == seg[39] != seg[40]
    assert seg[75] == -1 and seg[69] != seg[85]


def test_flag_replays_scoreboard_and_duplicates():
    n = 300
    frames = pd.DataFrame(dict(frame=np.arange(n), t=np.arange(n) / 10.0))
    seg = np.repeat([0, 1, 2], 100)
    rng = np.random.default_rng(0)
    th = rng.normal(size=(n, 50))
    th[200:] = th[50:150]  # segment 2 repeats footage from segment 0
    th /= np.linalg.norm(th, axis=1, keepdims=True)
    sb = np.ones(n)
    sb[100:200] = 0.1  # scoreboard hidden in segment 1
    segs = flag_replays(frames, seg, sb, th, SegmentConfig())
    assert segs["replay"].tolist() == [False, True, True]
    assert segs["replay_reason"].tolist() == ["", "no_scoreboard", "duplicate"]


def test_tracks_are_cut_where_the_jersey_color_changes_for_good():
    from playread.tracking.stitch import split_team_switches

    team = [0] * 20 + [1] * 20
    team[8] = 1  # one wrong label is not a switch
    team[30] = -1
    d = pd.DataFrame({"seg_id": 0, "track_id": 4, "frame": range(40), "team": team})
    other = pd.DataFrame({"seg_id": 1, "track_id": 4, "frame": range(40, 50), "team": 1})
    none = pd.DataFrame({"seg_id": 1, "track_id": -1, "frame": range(40, 43), "team": [0, 1, 0]})
    dets = pd.concat([d, other, none], ignore_index=True).sample(frac=1, random_state=0)
    out = split_team_switches(dets, 11).sort_index()
    ids = out["track_id"]
    assert ids[:20].nunique() == 1 and ids[20:40].nunique() == 1 and ids[40:50].nunique() == 1
    assert ids[:50].nunique() == 3
    assert out["team"][:40].tolist() == [0] * 20 + [1] * 20
    assert (ids[50:] == -1).all()
