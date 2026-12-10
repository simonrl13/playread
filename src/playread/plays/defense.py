"""Defender matching: who guards whom, per frame.

Each defender is assigned to one offensive player by Hungarian assignment on the distance
to that player's "guarding point" mu = w_o * offense + w_b * ball + w_r * rim
(Franks et al., 2015), then smoothed with a rolling mode to remove flicker.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from playread.plays.view import PossessionView


@dataclass(frozen=True)
class MatchingConfig:
    w_offense: float = 0.62
    w_ball: float = 0.11
    w_rim: float = 0.27
    smooth_frames: int = 13
    pre_screen_lag_s: float = 0.5


def guard_points(view: PossessionView, cfg: MatchingConfig) -> np.ndarray:
    ball = view.ball[:, None, :2]
    ball = np.where(np.isnan(ball), view.off, ball)  # no ball -> ignore its pull
    return cfg.w_offense * view.off + cfg.w_ball * ball + cfg.w_rim * view.rim[None, None, :]


def match_defenders(view: PossessionView, cfg: MatchingConfig) -> np.ndarray:
    """(F, n_def) index of the offensive player each defender guards (-1 if unknown)."""
    F, n_def, n_off = len(view.frames), view.deff.shape[1], view.off.shape[1]
    out = np.full((F, n_def), -1)
    if F == 0 or n_def == 0 or n_off == 0:
        return out
    mu = guard_points(view, cfg)
    cost = np.linalg.norm(view.deff[:, :, None, :] - mu[:, None, :, :], axis=-1)
    for f in range(F):
        c = cost[f]
        valid = ~np.isnan(c)
        if not valid.any():
            continue
        r, k = linear_sum_assignment(np.where(valid, c, 1e6))
        keep = valid[r, k]
        out[f, r[keep]] = k[keep]
    return _rolling_mode(out, cfg.smooth_frames, n_off)


def _rolling_mode(a: np.ndarray, window: int, n_values: int) -> np.ndarray:
    if window <= 1:
        return a
    F = len(a)
    half = window // 2
    out = a.copy()
    for j in range(a.shape[1]):
        onehot = np.zeros((F + 1, n_values))
        valid = a[:, j] >= 0
        onehot[1:][valid, a[valid, j]] = 1
        cum = onehot.cumsum(axis=0)
        lo = np.clip(np.arange(F) - half, 0, F)
        hi = np.clip(np.arange(F) + half + 1, 0, F)
        counts = cum[hi] - cum[lo]
        best = counts.argmax(axis=1)
        out[:, j] = np.where(counts.max(axis=1) > 0, best, -1)
    return out


def guard_of(assign: np.ndarray, n_off: int) -> np.ndarray:
    """(F, n_off) defender index guarding each offensive player (-1 if none; first if two)."""
    F, n_def = assign.shape
    out = np.full((F, n_off), -1)
    for d in range(n_def - 1, -1, -1):  # lowest defender index wins ties
        rows = assign[:, d] >= 0
        out[rows, assign[rows, d]] = d
    return out
