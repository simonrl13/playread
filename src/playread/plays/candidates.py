"""Recall-first ball-screen candidates, for human confirmation (CV data).

The strict screen rules (`screens.py`) need all four roles tracked through the screen and a
defender matching; on video that loses most real PnRs (occlusion at the screen, short
tracks). Candidates need only partial information:
  BH : the ball holder (gaps up to `holder_fill_s` filled with the last / next holder)
  S  : a teammate within `max_dist_bh_s` of BH, in the frontcourt, not sprinting (an unknown
       speed passes)
  D  : at least one defender within `max_dist_defender` of the BH–S contact point
BHD / SD are the defenders nearest BH / S at t0 (None if there aren't any). A person
confirms or rejects each candidate; only confirmed ones go to coverage analysis.
Source-agnostic like the rest of plays/: it takes a PossessionView.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from playread.plays.screens import _runs
from playread.plays.view import HZ, PossessionView, ball_holder, speeds

CANDIDATE_COLUMNS = [
    "frame",
    "t",
    "screener_id",
    "screenee_id",
    "screenee_def_id",
    "screener_def_id",
    "x",
    "y",
    "dist_to_rim",
    "on_ball",
    "min_sep",
    "defender_dist",
]


@dataclass(frozen=True)
class CandidateConfig:
    holder_max_dist: float = 1.0  # m, ball within this of a player = held
    holder_fill_s: float = 0.5  # BH = last / next known holder within this
    max_dist_bh_s: float = 3.0  # m, S this close to BH
    max_screener_speed: float = 2.5  # m/s, S not sprinting (NaN speed passes)
    min_dist_to_rim: float = 2.0  # m, S's distance to the rim
    max_dist_to_rim: float = 12.0
    max_dist_defender: float = 3.0  # m, some defender this close to the BH–S midpoint
    smoothing_frames: int = 5
    min_frames: int = 2
    max_gap_frames: int = 5
    dedupe_s: float = 2.0  # one candidate per BH within this (the tightest)
    # view lineups (build_view): CV tracks are fragments, so take more ids at lower presence
    lineup_min_presence: float = 0.1
    lineup_max_players: int = 10


def _filled_holder(view: PossessionView, cfg: CandidateConfig) -> np.ndarray:
    """Offensive ball holder index per frame (-1 unknown), gaps up to holder_fill_s filled."""
    team, idx = ball_holder(view, cfg.holder_max_dist, 10.0)
    h = np.where(team == "off", idx, -1).astype(float)
    h[h < 0] = np.nan
    lim = int(round(cfg.holder_fill_s * HZ))
    s = pd.Series(h)
    filled = s.ffill(limit=lim).fillna(s.bfill(limit=lim))
    return filled.fillna(-1).to_numpy(int)


def screen_candidates(view: PossessionView, cfg: CandidateConfig) -> pd.DataFrame:
    F, n_off = len(view.frames), view.off.shape[1]
    if F < 3 or n_off < 2:
        return pd.DataFrame(columns=CANDIDATE_COLUMNS)
    bh = _filled_holder(view, cfg)
    sp = speeds(view.off, view.t, cfg.smoothing_frames)
    rim_d = np.hypot(*(view.off - view.rim).transpose(2, 0, 1))  # (F, n_off)
    rows = np.arange(F)
    found = []
    for e in range(n_off):
        is_bh = bh == e
        if not is_bh.any():
            continue
        for s in range(n_off):
            if s == e:
                continue
            d_se = np.hypot(*(view.off[:, s] - view.off[:, e]).T)
            mid = (view.off[:, s] + view.off[:, e]) / 2
            if view.deff.shape[1]:
                dd = np.hypot(*(view.deff - mid[:, None, :]).transpose(2, 0, 1))
                d_def = np.nanmin(np.where(np.isnan(dd), np.inf, dd), axis=1)
            else:
                d_def = np.full(F, np.inf)
            with np.errstate(invalid="ignore"):
                cond = (
                    is_bh
                    & (d_se <= cfg.max_dist_bh_s)
                    & ~(sp[:, s] > cfg.max_screener_speed)
                    & (rim_d[:, s] >= cfg.min_dist_to_rim)
                    & (rim_d[:, s] <= cfg.max_dist_to_rim)
                    & (d_def <= cfg.max_dist_defender)
                )
            for a, b in _runs(cond, cfg.max_gap_frames, cfg.min_frames):
                seg = np.where(cond[a : b + 1], d_se[a : b + 1], np.inf)
                i0 = a + int(np.argmin(seg))
                bhd = _nearest(view.deff[i0], view.off[i0, e], exclude=-1)
                sd = _nearest(view.deff[i0], view.off[i0, s], exclude=bhd)
                px, py = view.off[i0, s]
                found.append(
                    {
                        "i0": i0,
                        "e": e,
                        "frame": int(view.frames[rows[i0]]),
                        "t": float(view.t[i0]),
                        "screener_id": view.off_ids[s],
                        "screenee_id": view.off_ids[e],
                        "screenee_def_id": view.def_ids[bhd] if bhd >= 0 else None,
                        "screener_def_id": view.def_ids[sd] if sd >= 0 else None,
                        "x": float(px),
                        "y": float(py),
                        "dist_to_rim": float(rim_d[i0, s]),
                        "on_ball": True,
                        "min_sep": float(d_se[i0]),
                        "defender_dist": float(d_def[i0]),
                    }
                )
    if not found:
        return pd.DataFrame(columns=CANDIDATE_COLUMNS)
    df = pd.DataFrame(found).sort_values(["e", "i0"])
    dd_frames = cfg.dedupe_s * HZ
    keep = []
    for _, g in df.groupby("e"):  # one per ball handler within dedupe_s: the tightest
        cluster: list = []
        for r in g.itertuples():
            if cluster and r.i0 - cluster[0].i0 > dd_frames:
                keep.append(min(cluster, key=lambda c: c.min_sep).Index)
                cluster = []
            cluster.append(r)
        keep.append(min(cluster, key=lambda c: c.min_sep).Index)
    return df.loc[keep, CANDIDATE_COLUMNS].sort_values("frame").reset_index(drop=True)


def _nearest(defs: np.ndarray, p: np.ndarray, exclude: int) -> int:
    """Index of the defender nearest p (-1 if none has a position)."""
    if not len(defs) or np.isnan(p).any():
        return -1
    d = np.hypot(*(defs - p).T)
    d = np.where(np.isnan(d), np.inf, d)
    if 0 <= exclude < len(d):
        d[exclude] = np.inf
    k = int(np.argmin(d))
    return k if np.isfinite(d[k]) else -1
