"""Simulated CV tracker output from clean tracking (SportVU), to benchmark stitching.

Broadcast CV loses players when they overlap (screens!) and then restarts them under a new
id; sometimes two close players swap ids. This module degrades clean trajectories in those
ways, so `tracking/stitch.py` can be scored with `tracking/mot_eval.py` against the truth.
It is a controlled simulation, not a measurement on video: numbers from it are about the
stitcher under stated failure rates, never about the CV pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SimConfig:
    hz: float = 10.0  # CV runs at ~10 Hz
    occlusion_m: float = 0.8  # a player closer than this to another can be lost
    p_miss_occluded: float = 0.6  # per frame, when occluded
    p_miss: float = 0.05  # per frame, anywhere
    noise_m: float = 0.25  # position noise (sd per axis)
    new_id_after_frames: int = 2  # a miss run at least this long restarts the track
    p_swap: float = 0.02  # per frame, for a pair of same-team players closer than occlusion_m


def simulate_tracker(clean: pd.DataFrame, cfg: SimConfig, seed: int = 0) -> pd.DataFrame:
    """clean: frame, t, entity_id, team_id, x, y (players only, one row per player-frame).
    -> rows (frame, t, track_id, team, x, y, truth) at `cfg.hz`, with misses, noise, id
    restarts after misses and id swaps between close teammates. `truth` = entity_id."""
    rng = np.random.default_rng(seed)
    t_all = np.sort(clean["t"].unique())
    step = 1.0 / cfg.hz
    keep_t = t_all[np.r_[0, np.flatnonzero(np.diff(np.floor(t_all / step)) > 0) + 1]]
    d = clean[clean["t"].isin(keep_t)].sort_values(["t", "entity_id"])
    teams = {e: i for i, e in enumerate(sorted(d["team_id"].unique()))}
    next_id = 0
    cur: dict[str, int] = {}  # entity -> current track id
    missed: dict[str, int] = {}  # entity -> consecutive missed frames
    rows = []
    for t, g in d.groupby("t", sort=True):
        ents = g["entity_id"].to_numpy()
        xy = g[["x", "y"]].to_numpy(float)
        team = g["team_id"].map(teams).to_numpy()
        dist = np.linalg.norm(xy[:, None] - xy[None], axis=2)
        np.fill_diagonal(dist, np.inf)
        close = dist < cfg.occlusion_m
        for i, j in zip(*np.nonzero(np.triu(close & (team[:, None] == team[None]))), strict=True):
            a, b = ents[i], ents[j]
            if a in cur and b in cur and rng.random() < cfg.p_swap:
                cur[a], cur[b] = cur[b], cur[a]
        for k, e in enumerate(ents):
            p = cfg.p_miss_occluded if close[k].any() else cfg.p_miss
            if rng.random() < p:
                missed[e] = missed.get(e, 0) + 1
                continue
            if e not in cur or missed.get(e, 0) >= cfg.new_id_after_frames:
                cur[e] = next_id
                next_id += 1
            missed[e] = 0
            x, y = xy[k] + rng.normal(0, cfg.noise_m, 2)
            rows.append(
                dict(
                    frame=int(g["frame"].iloc[k]),
                    t=float(t),
                    track_id=cur[e],
                    team=int(team[k]),
                    x=x,
                    y=y,
                    truth=e,
                )
            )
    return pd.DataFrame(rows)
