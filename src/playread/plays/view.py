"""PossessionView: one possession as dense arrays in attack-normalized coordinates.

Built only from TrackingFrame + a Possession row, so it works the same for SportVU and CV.
Offense attacks the rim at +x (see court/orientation.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from playread.court.orientation import normalize_frame
from playread.court.spec import CourtSpec
from playread.data.schema import BALL

HZ = 25.0


@dataclass
class PossessionView:
    frames: np.ndarray  # (F,) frame numbers
    t: np.ndarray  # (F,) wall-clock seconds
    elapsed: np.ndarray  # (F,) game seconds since the first frame (game clock if known)
    off_ids: list[str]
    def_ids: list[str]
    off: np.ndarray  # (F, n_off, 2)
    deff: np.ndarray  # (F, n_def, 2)
    ball: np.ndarray  # (F, 3) x, y, z (NaN when unknown)
    rim: np.ndarray  # (2,) the attacked rim, normalized (+x)
    coverage: float  # fraction of expected 25 Hz frames present

    def index_of(self, frame: int) -> int:
        """Position of `frame` (or the next available frame) in this view."""
        return int(min(np.searchsorted(self.frames, frame), len(self.frames) - 1))


def _lineup(df: pd.DataFrame, team: str, min_presence: float = 0.5, max_n: int = 5) -> list[str]:
    """Entities of `team` present in at least `min_presence` of the frames (handles stray
    rows), the `max_n` most present. CV tracks are fragments of a player, so a CV view may
    take more than 5 with a lower presence."""
    sub = df[df["team_id"] == team]
    n = df["frame"].nunique()
    counts = sub.groupby("entity_id")["frame"].nunique()
    ids = counts[counts >= min_presence * n].sort_values(ascending=False).index[:max_n]
    return sorted(ids)


def _positions(df: pd.DataFrame, ids: list[str], frames: np.ndarray) -> np.ndarray:
    out = np.full((len(frames), len(ids), 2), np.nan)
    if not ids:
        return out
    sub = df[df["entity_id"].isin(ids)]
    for j, eid in enumerate(ids):
        e = sub[sub["entity_id"] == eid].set_index("frame")[["x", "y"]].reindex(frames)
        out[:, j] = e.to_numpy()
    return out


def build_view(
    tracking: pd.DataFrame,
    *,
    offense_team: str,
    defense_team: str,
    start_frame: int,
    end_frame: int,
    attack_side: int,
    spec: CourtSpec,
    min_presence: float = 0.5,
    max_players: int = 5,
) -> PossessionView:
    sl = tracking[(tracking["frame"] >= start_frame) & (tracking["frame"] <= end_frame)]
    sl = normalize_frame(sl, attack_side)
    per_frame = sl.groupby("frame").agg(t=("t", "first"))
    if "game_clock" in sl.columns:
        per_frame["gc"] = sl.groupby("frame")["game_clock"].first()
    frames = per_frame.index.to_numpy()
    t = per_frame["t"].to_numpy(dtype=float)
    if "gc" in per_frame and per_frame["gc"].notna().all() and len(frames):
        gc = per_frame["gc"].to_numpy(dtype=float)
        elapsed = gc[0] - gc
    else:
        elapsed = t - (t[0] if len(t) else 0.0)
    off_ids = _lineup(sl, offense_team, min_presence, max_players)
    def_ids = _lineup(sl, defense_team, min_presence, max_players)
    b = sl[sl["entity_id"] == BALL].set_index("frame")[["x", "y", "z"]].reindex(frames)
    span = (t[-1] - t[0]) * HZ + 1 if len(t) else 0
    return PossessionView(
        frames=frames,
        t=t,
        elapsed=elapsed,
        off_ids=off_ids,
        def_ids=def_ids,
        off=_positions(sl, off_ids, frames),
        deff=_positions(sl, def_ids, frames),
        ball=b.to_numpy(dtype=float),
        rim=np.array(spec.rim(1)),
        coverage=float(len(frames) / span) if span else 0.0,
    )


def speeds(pos: np.ndarray, t: np.ndarray, smooth: int = 5) -> np.ndarray:
    """Speed (m/s) per frame and entity from positions (F, n, 2), smoothed (centered window)."""
    if len(t) < 2:
        return np.zeros(pos.shape[:2])
    v = np.gradient(pos, t, axis=0)
    sp = np.hypot(v[..., 0], v[..., 1])
    if smooth > 1:
        k = np.ones(smooth) / smooth
        pad = smooth // 2
        padded = np.pad(sp, ((pad, smooth - 1 - pad), (0, 0)), mode="edge")
        sp = np.stack([np.convolve(padded[:, j], k, mode="valid") for j in range(sp.shape[1])], 1)
    return sp


def ball_holder(view: PossessionView, max_dist: float, max_ball_z: float):
    """Per frame: (team, index) of the player holding the ball. team is 'off', 'def' or ''."""
    F = len(view.frames)
    team = np.full(F, "", dtype=object)
    idx = np.full(F, -1)
    if F == 0:
        return team, idx
    bxy = view.ball[:, None, :2]
    d_off = np.hypot(*(view.off - bxy).transpose(2, 0, 1)) if view.off.shape[1] else None
    d_def = np.hypot(*(view.deff - bxy).transpose(2, 0, 1)) if view.deff.shape[1] else None
    both = np.concatenate([d for d in (d_off, d_def) if d is not None], axis=1)
    both = np.where(np.isnan(both), np.inf, both)
    best = both.argmin(axis=1)
    dmin = both[np.arange(F), best]
    z = view.ball[:, 2]
    low = np.isnan(z) | (z <= max_ball_z)
    ok = (dmin <= max_dist) & low
    n_off = view.off.shape[1]
    team[ok & (best < n_off)] = "off"
    team[ok & (best >= n_off)] = "def"
    idx[ok] = np.where(best[ok] < n_off, best[ok], best[ok] - n_off)
    return team, idx
