import numpy as np
import pandas as pd

from playread.tracking.windows import (
    WindowConfig,
    ball_rows_25hz,
    resample_25hz,
    role_stability,
    window_id_coverage,
    windows,
)


def _rows(eid, team, t, x, y=0.0):
    return pd.DataFrame(
        dict(
            game_id="g",
            frame=np.round(t * 30).astype(int),
            t=t,
            entity_id=eid,
            team_id=team,
            jersey=None,
            x=x,
            y=y,
            z=np.nan,
            source="cv",
            conf=1.0,
        )
    )


def test_resample_25hz_interpolates_but_keeps_gaps():
    t = np.r_[np.arange(0, 1, 1 / 30), np.arange(2, 3, 1 / 30)]
    out = resample_25hz(_rows("p", "team_light", t, x=t * 2.0))
    assert out["frame"].between(0, 75).all()
    assert not out["frame"].between(26, 49).any()  # the 1 s gap stays open
    row = out[out["frame"] == 10].iloc[0]
    assert abs(row["x"] - 0.8) < 1e-6  # t = 0.4 s -> x = 0.8


def test_windows_pick_holder_team_and_half():
    t = np.arange(0, 10, 1 / 25)
    players = pd.concat(
        [_rows(f"o{k}", "team_light", t, x=8.0 + k * 0.1) for k in range(5)]
        + [_rows(f"d{k}", "team_dark", t, x=9.0 + k * 0.1) for k in range(5)]
    )
    players["frame"] = np.round(players["t"] * 25).astype(int)
    ball = pd.DataFrame(
        dict(
            frame=np.round(t * 25).astype(int),
            t=t,
            entity_id="ball",
            team_id="ball",
            x=8.0,
            y=0.0,
            holder="o0",
        )
    )
    segs = pd.DataFrame(dict(seg_id=[0], t0=[0.0], t1=[9.9], replay=[False]))
    w = windows(pd.concat([players, ball]), segs, WindowConfig())
    assert len(w) == 1
    assert w.iloc[0]["offense_team"] == "team_light" and w.iloc[0]["attack_side"] == 1
    segs["replay"] = True  # replays are never used
    assert windows(pd.concat([players, ball]), segs, WindowConfig()).empty


def test_role_stability_requires_all_roles_present():
    t = np.arange(0, 10, 1 / 25)
    tf = pd.concat(
        [_rows(e, "x", t, 0.0) for e in ("bh", "s", "bhd")] + [_rows("sd", "x", t[:150], 0.0)]
    )
    tf["frame"] = np.round(tf["t"] * 25).astype(int)
    pnrs = pd.DataFrame(
        dict(
            frame=[70, 200],  # window of the first: frames 8..132, inside sd's track
            screenee_id="bh",
            screener_id="s",
            screenee_def_id="bhd",
            screener_def_id="sd",
        )
    )
    out = role_stability(tf, pnrs, WindowConfig())
    assert out["stable"].tolist() == [True, False]  # sd's track ends at frame 150


def test_ball_rows_fill_25hz_grid_from_slower_video():
    # holder sampled at 15 Hz for 2 s: every 25 Hz frame in between gets a ball row
    t = np.arange(0, 2.0, 1 / 15)
    holders = pd.DataFrame({"t": t, "state": "held", "holder": "p1"})
    grid = np.arange(0, 51)
    players = pd.DataFrame(
        {"game_id": "g", "frame": grid, "t": grid / 25, "entity_id": "p1", "x": 1.0, "y": 2.0}
    )
    ball = ball_rows_25hz(holders, players)
    assert len(ball) >= 48  # 0 .. ~1.93 s on the 25 Hz grid
    assert (ball["holder"] == "p1").all()
    assert ball["frame"].is_unique


def test_window_id_coverage_counts_ids_spanning_the_window():
    f = np.arange(0, 250)  # 10 s at 25 Hz
    whole = pd.DataFrame({"frame": f, "entity_id": "a"})
    half = pd.DataFrame({"frame": f[:125], "entity_id": "b"})  # only the first 5 s
    tf25 = pd.concat([whole, half])
    segs = pd.DataFrame({"seg_id": [0], "t0": [0.0], "t1": [249 / 25], "replay": [False]})
    cov = window_id_coverage(tf25, segs, WindowConfig(), step_s=5.0)
    assert cov["stable_ids"].tolist() == [2, 1]
