"""CV tracking -> plays layer, without changing plays/.

CV has no play-by-play, so possessions are approximated by *windows*: a stretch of one camera
segment (no replay) where one team holds the ball most of the time and the players stand in
one half. Each window is handed to the same `build_view` / `detect_screens` the SportVU path
uses, on a 25 Hz resampled TrackingFrame.

ID-stability metric: for each detected PnR, does each of BH, S, BHD and SD keep ONE entity id
over the 5 s around the screen (present in >= `min_presence` of the frames)?
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from playread.court.spec import CourtSpec
from playread.plays.candidates import CandidateConfig, screen_candidates
from playread.plays.screens import ScreenConfig, detect_screens
from playread.plays.view import HZ, build_view

BALL = "ball"
ROLES = {"bh": "screenee_id", "s": "screener_id", "bhd": "screenee_def_id", "sd": "screener_def_id"}


@dataclass(frozen=True)
class WindowConfig:
    max_len_s: float = 12.0  # long segments are cut into windows of at most this
    overlap_s: float = 0.0  # consecutive windows overlap this much (no event cut at an edge)
    min_len_s: float = 4.0
    min_held_share: float = 0.3  # ball held in at least this share of the window
    min_team_share: float = 0.7  # ... and by the same team this much of the held time
    min_half_offset_m: float = 2.0  # players' median |x| beyond this: a half-court set
    holder_max_dist: float = 1.0
    stability_window_s: float = 5.0
    min_presence: float = 0.95


def resample_25hz(tf: pd.DataFrame, seg_of_frame: pd.Series | None = None) -> pd.DataFrame:
    """Per entity, linear interpolation of x, y onto the 25 Hz grid (frame = round(t * 25))
    inside each run of consecutive samples (no bridging of gaps the CV side left open)."""
    out = []
    for eid, g in tf.sort_values("t").groupby("entity_id"):
        t = g["t"].to_numpy(float)
        if len(t) < 2:
            continue
        dt = np.median(np.diff(t))
        breaks = np.flatnonzero(np.diff(t) > 2.5 * dt) + 1
        for run in np.split(np.arange(len(t)), breaks):
            if len(run) < 2:
                continue
            tr = t[run]
            grid = np.arange(np.ceil(tr[0] * HZ), np.floor(tr[-1] * HZ) + 1) / HZ
            if not len(grid):
                continue
            first = g.iloc[run[0]]
            out.append(
                pd.DataFrame(
                    {
                        "game_id": first["game_id"],
                        "frame": np.round(grid * HZ).astype(int),
                        "t": grid,
                        "entity_id": eid,
                        "team_id": first["team_id"],
                        "jersey": None,
                        "x": np.interp(grid, tr, g["x"].to_numpy(float)[run]),
                        "y": np.interp(grid, tr, g["y"].to_numpy(float)[run]),
                        "z": np.nan,
                        "source": "cv",
                        "conf": np.nan,
                    }
                )
            )
    return pd.concat(out, ignore_index=True) if out else tf.iloc[0:0]


def ball_rows_25hz(holders: pd.DataFrame, players25: pd.DataFrame) -> pd.DataFrame:
    """Ball at the holder's position while held (z unknown); no ball row otherwise.
    holders: t, state, holder (entity id) at the video rate. Every 25 Hz frame takes the
    nearest holder sample in time (within 0.75 of the video frame interval), so a video rate
    below 25 Hz doesn't leave every other 25 Hz frame without a ball."""
    hs = holders.sort_values("t")
    if len(hs) == 0:
        h = hs.assign(frame=pd.Series(dtype=int))
    else:
        ts = hs["t"].to_numpy(float)
        dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0 / HZ
        grid = np.arange(np.ceil(ts[0] * HZ), np.floor(ts[-1] * HZ) + 1).astype(int)
        tg = grid / HZ
        if len(ts) > 1:
            j = np.clip(np.searchsorted(ts, tg), 1, len(ts) - 1)
            j = np.where(np.abs(ts[j - 1] - tg) <= np.abs(ts[j] - tg), j - 1, j)
        else:
            j = np.zeros(len(grid), int)
        near = np.abs(ts[j] - tg) <= 0.75 * dt
        h = hs.iloc[j[near]].assign(frame=grid[near])
        h = h[h["state"] == "held"]
    pos = players25.set_index(["frame", "entity_id"])[["x", "y"]]
    keys = list(zip(h["frame"], h["holder"], strict=True))
    found = [k in pos.index for k in keys]
    h = h[found]
    xy = pos.loc[[k for k, f in zip(keys, found, strict=True) if f]].to_numpy()
    base = players25.iloc[0] if len(players25) else None
    return pd.DataFrame(
        {
            "game_id": base["game_id"] if base is not None else "",
            "frame": h["frame"].to_numpy(),
            "t": h["frame"].to_numpy() / HZ,
            "entity_id": BALL,
            "team_id": BALL,
            "jersey": None,
            "x": xy[:, 0] if len(xy) else [],
            "y": xy[:, 1] if len(xy) else [],
            "z": np.nan,
            "source": "cv",
            "conf": np.nan,
            "holder": h["holder"].to_numpy(),
        }
    )


def windows(tf25: pd.DataFrame, segments: pd.DataFrame, cfg: WindowConfig) -> pd.DataFrame:
    """Candidate pseudo-possessions: seg_id, start_frame, end_frame, offense_team,
    defense_team, attack_side."""
    players = tf25[tf25["entity_id"] != BALL]
    ball = tf25[tf25["entity_id"] == BALL]
    team_of = players.drop_duplicates("entity_id").set_index("entity_id")["team_id"]
    teams = sorted(t for t in players["team_id"].unique() if t not in (BALL, "unknown"))
    rows = []
    for s in segments[~segments["replay"]].itertuples():
        f0, f1 = int(round(s.t0 * HZ)), int(round(s.t1 * HZ))
        n = max(1, int(np.ceil((f1 - f0) / (cfg.max_len_s * HZ))))
        edges = np.linspace(f0, f1, n + 1).astype(int)
        ov = int(round(cfg.overlap_s * HZ / 2))
        spans = [
            (max(a - ov, f0), min(b + ov, f1)) for a, b in zip(edges[:-1], edges[1:], strict=True)
        ]
        for a, b in spans:
            if (b - a) / HZ < cfg.min_len_s:
                continue
            bw = ball[(ball["frame"] >= a) & (ball["frame"] <= b)]
            if len(bw) < cfg.min_held_share * (b - a):
                continue
            hold_team = bw["holder"].map(team_of)
            share = hold_team.value_counts(normalize=True)
            if share.empty or share.iloc[0] < cfg.min_team_share or share.index[0] not in teams:
                continue
            off = share.index[0]
            others = [t for t in teams if t != off]
            if not others:
                continue
            pw = players[(players["frame"] >= a) & (players["frame"] <= b)]
            mx = float(np.median(pw["x"]))
            if abs(mx) < cfg.min_half_offset_m:
                continue
            rows.append(
                dict(
                    seg_id=int(s.seg_id),
                    start_frame=a,
                    end_frame=b,
                    offense_team=off,
                    defense_team=others[0],
                    attack_side=int(np.sign(mx)),
                )
            )
    return pd.DataFrame(rows)


def detect_candidates(
    tf25: pd.DataFrame,
    wins: pd.DataFrame,
    spec: CourtSpec,
    ccfg: CandidateConfig,
) -> pd.DataFrame:
    """Recall-first PnR candidates per window (plays/candidates.py), with the window's teams;
    duplicates from overlapping windows (same ball handler within dedupe_s) are merged."""
    found = []
    for w in wins.itertuples():
        view = build_view(
            tf25,
            offense_team=w.offense_team,
            defense_team=w.defense_team,
            start_frame=w.start_frame,
            end_frame=w.end_frame,
            attack_side=w.attack_side,
            spec=spec,
            min_presence=ccfg.lineup_min_presence,
            max_players=ccfg.lineup_max_players,
        )
        c = screen_candidates(view, ccfg)
        if len(c):
            found.append(
                c.assign(seg_id=w.seg_id, offense_team=w.offense_team, defense_team=w.defense_team)
            )
    if not found:
        return pd.DataFrame()
    df = pd.concat(found, ignore_index=True).sort_values("t")
    keep, last = [], {}
    for r in df.itertuples():
        k = r.screenee_id
        if k in last and r.t - df.at[last[k], "t"] <= ccfg.dedupe_s:
            if r.min_sep < df.at[last[k], "min_sep"]:
                keep[keep.index(last[k])] = r.Index
                last[k] = r.Index
            continue
        keep.append(r.Index)
        last[k] = r.Index
    return df.loc[keep].reset_index(drop=True)


def detect_pnrs(
    tf25: pd.DataFrame,
    wins: pd.DataFrame,
    spec: CourtSpec,
    scfg: ScreenConfig,
    cfg: WindowConfig,
) -> pd.DataFrame:
    """On-ball screens per window (plays/ code unchanged), with the window's teams."""
    found = []
    for w in wins.itertuples():
        view = build_view(
            tf25,
            offense_team=w.offense_team,
            defense_team=w.defense_team,
            start_frame=w.start_frame,
            end_frame=w.end_frame,
            attack_side=w.attack_side,
            spec=spec,
        )
        if len(view.off_ids) < 2 or not len(view.def_ids):
            continue
        sc = detect_screens(view, scfg, holder_max_dist=cfg.holder_max_dist, holder_max_z=10.0)
        if len(sc):
            sc = sc[sc["on_ball"].astype(bool)].assign(
                seg_id=w.seg_id, offense_team=w.offense_team, defense_team=w.defense_team
            )
            found.append(sc)
    return pd.concat(found, ignore_index=True) if found else pd.DataFrame()


def role_stability(tf25: pd.DataFrame, pnrs: pd.DataFrame, cfg: WindowConfig) -> pd.DataFrame:
    """Per PnR: presence of each role's entity over the stability window, and `stable`
    (all four roles present >= min_presence)."""
    if pnrs.empty:
        return pnrs.assign(stable=pd.Series(dtype=bool))
    half = int(round(cfg.stability_window_s * HZ / 2))
    by_entity = {e: set(g["frame"]) for e, g in tf25.groupby("entity_id")}
    out = pnrs.copy()
    for role, col in ROLES.items():
        pres = []
        for f, eid in zip(out["frame"], out[col], strict=True):
            frames = by_entity.get(eid, set()) if isinstance(eid, str) else set()
            want = range(int(f) - half, int(f) + half + 1)
            pres.append(sum(x in frames for x in want) / len(want))
        out[f"presence_{role}"] = pres
    pcols = [f"presence_{r}" for r in ROLES]
    out["stable"] = (out[pcols] >= cfg.min_presence).all(axis=1)
    return out


def window_id_coverage(
    tf25: pd.DataFrame, segments: pd.DataFrame, cfg: WindowConfig, step_s: float = 2.5
) -> pd.DataFrame:
    """Proxy for the PnR ID-stability metric that needs no PnR detection: 5 s windows every
    `step_s` inside non-replay segments; per window, the number of player ids present in
    >= `min_presence` of its frames (10 = everyone on court kept one id throughout)."""
    players = tf25[tf25["entity_id"] != BALL]
    frames_of = {e: np.sort(g["frame"].to_numpy()) for e, g in players.groupby("entity_id")}
    n = int(round(cfg.stability_window_s * HZ))
    rows = []
    for s in segments[~segments["replay"]].itertuples():
        f0, f1 = int(round(s.t0 * HZ)), int(round(s.t1 * HZ))
        for a in range(f0, f1 - n + 2, int(round(step_s * HZ))):  # window ends <= f1
            b = a + n - 1
            stable = sum(
                (np.searchsorted(fr, b, "right") - np.searchsorted(fr, a, "left"))
                >= cfg.min_presence * n
                for fr in frames_of.values()
            )
            rows.append(dict(seg_id=int(s.seg_id), start_frame=a, stable_ids=int(stable)))
    return pd.DataFrame(rows)
