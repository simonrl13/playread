"""Post-hoc tracklet stitching inside one camera segment, then gap interpolation.

Offline: a tracklet that ends is linked to one that starts shortly after, near where the first
one was heading, with a compatible team colour. One global assignment (Hungarian) per segment,
so each tracklet has at most one successor and one predecessor; chains follow.

Input rows: one per detection with columns seg_id, frame, t, track_id, x, y (court meters;
NaN if the frame had no court mapping) and team (int; -1 = unknown).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class StitchConfig:
    max_gap_s: float = 2.0  # longest gap bridged between two tracklets
    base_radius_m: float = 1.0  # allowed distance from the predicted position at gap 0
    speed_m_s: float = 3.0  # + this much per second of gap (players move, predictions drift)
    velocity_window_s: float = 0.5  # end/start velocity from this much of each tracklet
    max_pred_s: float = 0.5  # extrapolate the velocity at most this long, then hold
    min_tracklet_frames: int = 3  # shorter tracklets are dropped as noise before stitching
    max_interp_s: float = 1.0  # gaps up to this long are interpolated after stitching


@dataclass
class _Tracklet:
    tid: int
    team: int
    t0: float
    t1: float
    p0: np.ndarray
    p1: np.ndarray
    v0: np.ndarray
    v1: np.ndarray


def _velocity(t: np.ndarray, xy: np.ndarray) -> np.ndarray:
    ok = np.isfinite(xy).all(axis=1)
    if ok.sum() < 2 or np.ptp(t[ok]) <= 0:
        return np.zeros(2)
    tt, pp = t[ok], xy[ok]
    return np.array([np.polyfit(tt, pp[:, k], 1)[0] for k in (0, 1)])


def _summaries(seg: pd.DataFrame, cfg: StitchConfig) -> list[_Tracklet]:
    out = []
    for tid, g in seg.groupby("track_id"):
        g = g.sort_values("t")
        t, xy = g["t"].to_numpy(float), g[["x", "y"]].to_numpy(float)
        ok = np.isfinite(xy).all(axis=1)
        if ok.sum() == 0:
            continue
        team_votes = g.loc[g["team"] >= 0, "team"]
        team = int(team_votes.mode().iloc[0]) if len(team_votes) else -1
        first, last = np.flatnonzero(ok)[0], np.flatnonzero(ok)[-1]
        w = cfg.velocity_window_s
        head = (t >= t[first]) & (t <= t[first] + w)
        tail = (t >= t[last] - w) & (t <= t[last])
        out.append(
            _Tracklet(
                int(tid),
                team,
                float(t[first]),
                float(t[last]),
                xy[first],
                xy[last],
                _velocity(t[head], xy[head]),
                _velocity(t[tail], xy[tail]),
            )
        )
    return out


def link_cost(a: _Tracklet, b: _Tracklet, cfg: StitchConfig) -> float:
    """Distance (m) between where `a` should be and where `b` starts, or inf if not allowed."""
    gap = b.t0 - a.t1
    if gap <= 0 or gap > cfg.max_gap_s:
        return np.inf
    if a.team >= 0 and b.team >= 0 and a.team != b.team:
        return np.inf
    h = min(gap, cfg.max_pred_s)
    pred = a.p1 + a.v1 * h
    back = b.p0 - b.v0 * h  # also predict b backwards; take the better of both
    d = min(np.hypot(*(pred - b.p0)), np.hypot(*(back - a.p1)))
    return float(d) if d <= cfg.base_radius_m + cfg.speed_m_s * gap else np.inf


def stitch_segment(seg: pd.DataFrame, cfg: StitchConfig) -> dict[int, int]:
    """track_id -> stitched id (the id of the chain's first tracklet) for one segment."""
    tr = _summaries(seg, cfg)
    n = len(tr)
    mapping = {t.tid: t.tid for t in tr}
    if n < 2:
        return mapping
    cost = np.full((n, n), np.inf)
    for i, a in enumerate(tr):
        for j, b in enumerate(tr):
            if i != j:
                cost[i, j] = link_cost(a, b, cfg)
    big = 1e6
    rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, big))
    succ = {i: j for i, j in zip(rows, cols, strict=True) if cost[i, j] < big}
    pred = {j: i for i, j in succ.items()}
    for i in range(n):
        if i in pred:
            continue
        head, k = tr[i].tid, i
        while k in succ:
            k = succ[k]
            mapping[tr[k].tid] = head
    return mapping


def split_team_switches(dets: pd.DataFrame, window: int) -> pd.DataFrame:
    """Cut tracks that jump to a player of the other team (or a referee). Each detection gets
    the most common `team` of its track over a centered `window` of detections; where that
    changes, a new track id starts. `team` becomes the local vote. Isolated wrong labels
    don't split a track. Needs seg_id, track_id, frame, team; unknown teams (-1) don't vote.
    An optional column `team_weight` makes clear readings count more than covered ones."""
    out = dets.sort_values(["seg_id", "track_id", "frame"]).copy()
    key = [out["seg_id"], out["track_id"]]
    teams = sorted(t for t in out["team"].unique() if t >= 0)
    if not teams or window < 2:
        return dets
    weight = out["team_weight"].fillna(0.0) if "team_weight" in out else 1.0
    votes = np.column_stack(
        [
            ((out["team"] == k) * weight)
            .groupby(key)
            .transform(lambda s: s.rolling(window, center=True, min_periods=1).sum())
            for k in teams
        ]
    )
    vote = np.where(votes.max(axis=1) > 0, np.array(teams)[votes.argmax(axis=1)], -1)
    new_track = (out[["seg_id", "track_id"]].diff() != 0).any(axis=1).to_numpy()
    flip = np.r_[False, vote[1:] != vote[:-1]]
    tracked = out["track_id"].to_numpy() >= 0
    ids = np.cumsum(new_track | flip)
    out["track_id"] = np.where(tracked, ids, -1)
    out["team"] = np.where(tracked, vote, out["team"])
    return out.loc[dets.index]


def stitch(dets: pd.DataFrame, cfg: StitchConfig) -> pd.DataFrame:
    """Adds `stitched_id` (unique across segments: "<seg>_<id>"). Tracklets shorter than
    `min_tracklet_frames` get stitched_id None."""
    out = dets.reset_index(drop=True)
    out["stitched_id"] = None
    for seg_id, seg in out.groupby("seg_id"):
        sizes = seg.groupby("track_id")["frame"].transform("size")
        keep = seg[(seg["track_id"] >= 0) & (sizes >= cfg.min_tracklet_frames)]
        m = stitch_segment(keep, cfg)
        # tracklets without a summary (e.g. no court position: all boxes truncated by an
        # overlay) aren't linked and keep their own id
        ids = keep["track_id"].map(m).fillna(keep["track_id"])
        out.loc[keep.index, "stitched_id"] = [f"{seg_id}_{int(i)}" for i in ids]
    return out


def interpolate_gaps(
    rows: pd.DataFrame, fps: float, max_gap_s: float, step: int = 1
) -> pd.DataFrame:
    """Linear interpolation of x, y per entity over missing frames (every `step`-th video
    frame; `fps` = video frame rate) for gaps up to `max_gap_s`. Rows: entity_id, frame, t,
    x, y (+ other columns copied from the previous row). Interpolated rows get conf NaN and
    interp True."""
    parts = []
    max_gap = int(round(max_gap_s * fps / step))
    for _eid, g in rows.sort_values("frame").groupby("entity_id", sort=False):
        g = g.drop_duplicates("frame")
        frames = g["frame"].to_numpy()
        full = np.arange(frames[0], frames[-1] + 1, step)
        r = g.set_index("frame").reindex(full)
        missing = r["x"].isna().to_numpy()
        run_id = np.cumsum(~missing)
        run_len = pd.Series(missing).groupby(run_id).transform("sum").to_numpy()
        fill = missing & (run_len <= max_gap)
        r["interp"] = False
        if fill.any():
            r.loc[full[fill], "interp"] = True
            for c in ("x", "y", "t"):
                r[c] = r[c].interpolate(limit_area="inside")
            r = r.ffill()
            r.loc[full[fill], "conf"] = np.nan
        r = r[~missing | fill]
        parts.append(r.reset_index(names="frame"))
    return pd.concat(parts, ignore_index=True) if parts else rows.assign(interp=False)
