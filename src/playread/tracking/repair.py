"""Fill short gaps and smooth positions before the play detectors see them.

Detectors look at speeds and at who is next to whom, so they need each player present and
moving smoothly. A filled position is a guess (straight line between two sightings) and is
flagged `guess`; longer gaps stay gaps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


@dataclass(frozen=True)
class RepairConfig:
    max_fill_s: float = 2.0  # straight-line fill of gaps up to this long
    smooth_s: float = 0.3  # sd of the Gaussian smoothing of positions
    max_fill_speed: float = 6.0  # m/s: a gap that needs a faster run is left open


def _runs(present: np.ndarray) -> list[tuple[int, int]]:
    e = np.flatnonzero(np.diff(np.r_[0, present.astype(int), 0]))
    return list(zip(e[::2], e[1::2], strict=True))


def repair_track(t: np.ndarray, xy: np.ndarray, cfg: RepairConfig) -> tuple[np.ndarray, np.ndarray]:
    """xy (n, 2) on regular times t, NaN where the player wasn't seen -> (repaired xy, guess
    mask). Smoothing never crosses a gap that stays open."""
    out, guess = xy.copy(), np.zeros(len(t), bool)
    seen = _runs(np.isfinite(xy).all(axis=1))
    for (_, a), (b, _) in zip(seen[:-1], seen[1:], strict=True):
        dt = t[b] - t[a - 1]
        if dt <= cfg.max_fill_s + 1e-6 and np.linalg.norm(xy[b] - xy[a - 1]) <= (
            cfg.max_fill_speed * dt + 1.0
        ):
            w = (t[a:b] - t[a - 1]) / dt
            out[a:b] = xy[a - 1] + w[:, None] * (xy[b] - xy[a - 1])
            guess[a:b] = True
    if cfg.smooth_s > 0 and len(t) > 1:
        sd = cfg.smooth_s / float(np.median(np.diff(t)))
        for a, b in _runs(np.isfinite(out).all(axis=1)):
            out[a:b] = gaussian_filter1d(out[a:b], sd, axis=0, mode="nearest")
    return out, guess


def repair_players(rows: pd.DataFrame, cfg: RepairConfig, by: str = "player") -> pd.DataFrame:
    """rows: frame, t, `by`, team_id, x, y of one live stretch, one row per player and frame.
    -> the same columns on every frame a player is seen or filled in, plus `guess`."""
    fr = rows.drop_duplicates("frame").sort_values("frame")
    frames, t = fr["frame"].to_numpy(), fr["t"].to_numpy(float)
    parts = []
    for who, g in rows.groupby(by):
        xy = g.set_index("frame")[["x", "y"]].reindex(frames).to_numpy(float)
        out, guess = repair_track(t, xy, cfg)
        ok = np.isfinite(out).all(axis=1)
        parts.append(
            pd.DataFrame(
                {
                    "frame": frames[ok],
                    "t": t[ok],
                    by: who,
                    "team_id": g["team_id"].iloc[0],
                    "x": out[ok, 0],
                    "y": out[ok, 1],
                    "guess": guess[ok],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)
