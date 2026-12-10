"""Rule-based screen detection on a PossessionView.

A screen at t0 (CLAUDE.md): screener S roughly stationary, in contact (< ~1.5 m) with the
screenee E's defender (ED = whoever guarded E shortly before), while E moves past S.
A screen is a ball screen (pick-and-roll) when E holds the ball around t0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from playread.court.orientation import side_label
from playread.plays.defense import MatchingConfig, guard_of, match_defenders
from playread.plays.view import HZ, PossessionView, ball_holder, speeds


@dataclass(frozen=True)
class ScreenerConfig:
    max_speed: float = 1.0
    max_dist_to_screenee_defender: float = 1.5
    max_dist_to_rim: float = 11.0
    min_dist_to_rim: float = 3.0


@dataclass(frozen=True)
class ScreeneeConfig:
    max_dist_to_screener: float = 2.5
    min_speed: float = 1.0
    pass_window_s: float = 0.75


@dataclass(frozen=True)
class EventConfig:
    min_frames: int = 3
    max_gap_frames: int = 3
    dedupe_s: float = 1.5
    live_ball_only: bool = True


@dataclass(frozen=True)
class OnBallConfig:
    holder_window_s: float = 0.5
    min_hold_fraction: float = 0.6
    min_dist_to_rim: float = 4.5


@dataclass(frozen=True)
class LocationConfig:
    middle_half_width: float = 2.45


@dataclass(frozen=True)
class ScreenConfig:
    smoothing_frames: int = 5
    screener: ScreenerConfig = field(default_factory=ScreenerConfig)
    screenee: ScreeneeConfig = field(default_factory=ScreeneeConfig)
    event: EventConfig = field(default_factory=EventConfig)
    defender_matching: MatchingConfig = field(default_factory=MatchingConfig)
    on_ball: OnBallConfig = field(default_factory=OnBallConfig)
    location: LocationConfig = field(default_factory=LocationConfig)


SCREEN_COLUMNS = [
    "frame",
    "t",
    "elapsed",
    "screener_id",
    "screenee_id",
    "screenee_def_id",
    "screener_def_id",
    "x",
    "y",
    "dist_to_rim",
    "side",
    "on_ball",
    "min_sep",
]


def _runs(mask: np.ndarray, max_gap: int, min_len: int) -> list[tuple[int, int]]:
    """[start, end] index pairs of True runs, merging gaps <= max_gap."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    runs, s, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > max_gap + 1:
            runs.append((s, prev))
            s = i
        prev = i
    runs.append((s, prev))
    return [(a, b) for a, b in runs if b - a + 1 >= min_len]


def _clock_running(view: PossessionView, i: int, half: int = 5) -> bool:
    lo, hi = max(i - half, 0), min(i + half, len(view.frames) - 1)
    return bool(view.elapsed[hi] - view.elapsed[lo] > 0.5 * (view.t[hi] - view.t[lo]))


def detect_screens(
    view: PossessionView,
    cfg: ScreenConfig,
    *,
    holder_max_dist: float = 1.0,
    holder_max_z: float = 2.5,
    first_index: int = 0,
    assign: np.ndarray | None = None,
) -> pd.DataFrame:
    """Screens in `view` from index `first_index` on (e.g. the frame possession was gained)."""
    F, n_off = len(view.frames), view.off.shape[1]
    if F < 3 or n_off < 2 or view.deff.shape[1] == 0:
        return pd.DataFrame(columns=SCREEN_COLUMNS)
    if assign is None:
        assign = match_defenders(view, cfg.defender_matching)
    guards = guard_of(assign, n_off)
    sp = speeds(view.off, view.t, cfg.smoothing_frames)
    h_team, h_idx = ball_holder(view, holder_max_dist, holder_max_z)
    lag = int(round(cfg.defender_matching.pre_screen_lag_s * HZ))
    w = int(round(cfg.screenee.pass_window_s * HZ))
    hw = int(round(cfg.on_ball.holder_window_s * HZ))
    rim_d = np.hypot(*(view.off - view.rim).transpose(2, 0, 1))  # (F, n_off)
    rows_idx = np.arange(F)
    lagged = np.clip(rows_idx - lag, 0, F - 1)

    found = []
    for s in range(n_off):
        for e in range(n_off):
            if s == e:
                continue
            ed = guards[lagged, e]
            ed_pos = np.where((ed >= 0)[:, None], view.deff[rows_idx, np.clip(ed, 0, None)], np.nan)
            d_s_ed = np.hypot(*(view.off[:, s] - ed_pos).T)
            d_se = np.hypot(*(view.off[:, s] - view.off[:, e]).T)
            with np.errstate(invalid="ignore"):
                cond = (
                    (sp[:, s] < cfg.screener.max_speed)
                    & (d_s_ed < cfg.screener.max_dist_to_screenee_defender)
                    & (d_se < cfg.screenee.max_dist_to_screener)
                    & (sp[:, e] > cfg.screenee.min_speed)
                    & (rim_d[:, s] < cfg.screener.max_dist_to_rim)
                    & (rim_d[:, s] >= cfg.screener.min_dist_to_rim)
                )
            cond[:first_index] = False
            for a, b in _runs(cond, cfg.event.max_gap_frames, cfg.event.min_frames):
                seg = d_se[a : b + 1]
                i0 = a + int(np.nanargmin(seg))
                lo, hi = max(i0 - w, 0), min(i0 + w, F - 1)
                u = view.off[hi, e] - view.off[lo, e]
                n = np.hypot(*u)
                if not n > 0.5:  # screenee must actually travel past
                    continue
                u = u / n
                before = (view.off[lo, e] - view.off[i0, s]) @ u
                after = (view.off[hi, e] - view.off[i0, s]) @ u
                if not (before < 0 < after):
                    continue
                if cfg.event.live_ball_only and not _clock_running(view, i0):
                    continue  # dead ball (e.g. screens before an inbound)
                # Ball screen: the screenee held (or dribbled) the ball through most of the window
                # *before* t0
                # (a catch after the screen is an off-ball screen, e.g. to get open).
                win = slice(max(i0 - hw, 0), i0 + 1)
                held = (h_team[win] == "off") & (h_idx[win] == e)
                on_ball = bool(held.mean() >= cfg.on_ball.min_hold_fraction)
                on_ball &= bool(rim_d[i0, s] >= cfg.on_ball.min_dist_to_rim)
                sd = guards[lagged[i0], s]
                px, py = view.off[i0, s]
                found.append(
                    {
                        "i0": i0,
                        "s": s,
                        "frame": int(view.frames[i0]),
                        "t": float(view.t[i0]),
                        "elapsed": float(view.elapsed[i0]),
                        "screener_id": view.off_ids[s],
                        "screenee_id": view.off_ids[e],
                        "screenee_def_id": view.def_ids[ed[i0]] if ed[i0] >= 0 else None,
                        "screener_def_id": view.def_ids[sd] if sd >= 0 else None,
                        "x": float(px),
                        "y": float(py),
                        "dist_to_rim": float(rim_d[i0, s]),
                        "side": side_label(py, cfg.location.middle_half_width),
                        "on_ball": on_ball,
                        "min_sep": float(d_se[i0]),
                    }
                )
    if not found:
        return pd.DataFrame(columns=SCREEN_COLUMNS)
    df = pd.DataFrame(found).sort_values(["s", "i0"])
    # Same screener within dedupe_s -> one screen: prefer the ball screen, then the tightest.
    dd = cfg.event.dedupe_s * HZ
    keep = []
    for _, g in df.groupby("s"):
        cluster: list = []
        for r in g.itertuples():
            if cluster and r.i0 - cluster[0].i0 > dd:
                keep.append(min(cluster, key=lambda c: (not c.on_ball, c.min_sep)).Index)
                cluster = []
            cluster.append(r)
        keep.append(min(cluster, key=lambda c: (not c.on_ball, c.min_sep)).Index)
    return df.loc[keep, SCREEN_COLUMNS].sort_values("frame").reset_index(drop=True)
