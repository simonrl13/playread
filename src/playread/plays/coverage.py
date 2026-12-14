"""Rule-based PnR coverage classifier v1 (rules from CLAUDE.md, thresholds in
configs/coverage.yaml).

Judged in the window [t0, t0 + window_after_screen] relative to the screen point P and the
rim R, in attack-normalized coordinates. Precedence: blitz > switch > hedge > drop > other.
  blitz  : BHD and SD both within max_dist of BH for >= min_duration, SD not back on S
  switch : at the end of the window SD is on BH and BHD is on S
  hedge  : SD steps up to (or above) P's level near BH, then recovers to S
  drop   : SD stays deeper than P (toward R), near the P-R line, without touching BH
  ice    : needs pre-screen positioning — Phase 2+, reported as "other"
  unclear: BH, S, BHD or SD is missing (no id, or no position) in more than `max_missing` of
           the window -- common on CV data; features use the frames where all four are seen
Inputs are TrackingFrame + Possession + PnR tables only (SportVU or CV).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from playread.court.spec import CourtSpec
from playread.plays.view import HZ, PossessionView, build_view

COVERAGES = ("blitz", "switch", "hedge", "drop", "other", "unclear", "unknown")


@dataclass(frozen=True)
class DropConfig:
    min_depth_below_screen: float = 2.5  # m, SD's median depth below P (toward the rim)
    min_dist_to_bh: float = 1.0  # m, SD never closer to BH than this ("doesn't touch")
    max_dist_off_line: float = 2.5  # m, SD stays near the P-R line


@dataclass(frozen=True)
class HedgeConfig:
    max_dist_to_bh: float = 2.0  # m, SD this close to BH ...
    level_tolerance: float = 0.5  # m, ... while at most this much deeper than P
    recover_end_s: float = 0.5  # s, at the end SD is closer to S than to BH


@dataclass(frozen=True)
class BlitzConfig:
    max_dist_to_bh: float = 2.0  # m, both defenders within this of BH
    min_duration: float = 0.5  # s, consecutive


@dataclass(frozen=True)
class SwitchConfig:
    end_s: float = 0.5  # s, judged over the last part of the window
    min_fraction: float = 0.6  # of those frames with SD nearer BH and BHD nearer S


@dataclass(frozen=True)
class CoverageConfig:
    window_after_screen: float = 2.0
    max_missing: float = 0.3  # a role missing in more of the window than this -> "unclear"
    drop: DropConfig = field(default_factory=DropConfig)
    hedge: HedgeConfig = field(default_factory=HedgeConfig)
    blitz: BlitzConfig = field(default_factory=BlitzConfig)
    switch: SwitchConfig = field(default_factory=SwitchConfig)


FEATURES = (
    "blitz_s",
    "switch_fraction",
    "sd_hedge_contact",
    "sd_recovered",
    "sd_median_depth",
    "sd_min_dist_bh",
    "sd_max_off_line",
)


def _longest_run_s(mask: np.ndarray, t: np.ndarray) -> float:
    best, start = 0.0, None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if start is not None and (not m or i == len(mask) - 1):
            end = i if m else i - 1
            best = max(best, float(t[end] - t[start]) + 1.0 / HZ)
            start = None
    return best


def _dist_to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    u = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
    return np.hypot(*(p - (a + u[:, None] * ab)).T)


def coverage_features(
    view: PossessionView, pnr: pd.Series | dict, cfg: CoverageConfig
) -> dict | None:
    """Window features for one PnR from BH, S, BHD and SD only. {"unclear": True, ...} when
    a role has no id or no position in more than `max_missing` of the window (features are
    computed on the frames where all four are seen); None if the window is too short."""
    ids = [pnr.get("screenee_id"), pnr.get("screener_id")]
    dids = [pnr.get("screenee_def_id"), pnr.get("screener_def_id")]
    i0 = view.index_of(int(pnr["frame"]))
    clock = view.elapsed if np.ptp(view.elapsed[i0:]) > 0 else view.t  # stopped clock: wall time
    i1 = int(np.searchsorted(clock, clock[i0] + cfg.window_after_screen, side="right")) - 1
    sl = slice(i0, max(i1, i0) + 1)
    n = len(view.t[sl])
    if n < 3:
        return None

    def track(e, pool, arr):
        if not isinstance(e, str) or e not in pool:
            return np.full((n, 2), np.nan)
        return arr[sl, pool.index(e)]

    bh, s = (track(e, view.off_ids, view.off) for e in ids)
    bhd, sd = (track(e, view.def_ids, view.deff) for e in dids)
    missing = [float(np.isnan(a).any(axis=1).mean()) for a in (bh, s, bhd, sd)]
    if max(missing) > cfg.max_missing:
        return {"unclear": True, "max_missing": max(missing)}
    seen = ~np.isnan(np.stack([bh, s, bhd, sd])).any(axis=(0, 2))
    if seen.sum() < 3:
        return {"unclear": True, "max_missing": max(missing)}
    bh, s, bhd, sd = bh[seen], s[seen], bhd[seen], sd[seen]
    t = view.t[sl][seen]
    d = lambda a, b: np.hypot(*(a - b).T)  # noqa: E731
    P, R = np.array([float(pnr["x"]), float(pnr["y"])]), view.rim
    depth = np.hypot(*(P - R)) - d(sd, R[None, :])  # > 0: SD deeper than P (toward rim)
    d_sd_bh, d_bhd_bh, d_sd_s, d_bhd_s = d(sd, bh), d(bhd, bh), d(sd, s), d(bhd, s)
    end = t >= t[-1] - cfg.switch.end_s + 1e-9
    b = cfg.blitz
    h = cfg.hedge
    rec = t >= t[-1] - h.recover_end_s + 1e-9
    return {
        "blitz_s": _longest_run_s(
            (d_sd_bh <= b.max_dist_to_bh) & (d_bhd_bh <= b.max_dist_to_bh), t
        ),
        "switch_fraction": float(
            np.mean((d_sd_bh < d_bhd_bh) & (d_bhd_s < d_sd_s) & end) / end.mean()
        ),
        "sd_hedge_contact": bool(
            np.any((d_sd_bh <= h.max_dist_to_bh) & (depth <= h.level_tolerance))
        ),
        "sd_recovered": bool(np.mean(d_sd_s[rec] < d_sd_bh[rec]) > 0.5),
        "sd_median_depth": float(np.median(depth)),
        "sd_min_dist_bh": float(d_sd_bh.min()),
        "sd_max_off_line": float(_dist_to_segment(sd, P, R).max()),
    }


def classify_coverage(f: dict | None, cfg: CoverageConfig) -> str:
    if f is None:
        return "unknown"
    if f.get("unclear"):
        return "unclear"
    if f["blitz_s"] >= cfg.blitz.min_duration and not f["sd_recovered"]:
        return "blitz"  # a trap stays on BH; if SD gets back to S it is a hedge candidate
    if f["switch_fraction"] >= cfg.switch.min_fraction:
        return "switch"
    if f["sd_hedge_contact"] and f["sd_recovered"]:
        return "hedge"
    dc = cfg.drop
    if (
        f["sd_median_depth"] >= dc.min_depth_below_screen
        and f["sd_min_dist_bh"] >= dc.min_dist_to_bh
        and f["sd_max_off_line"] <= dc.max_dist_off_line
    ):
        return "drop"
    return "other"


def classify_pnrs(
    tracking: pd.DataFrame,
    possessions: pd.DataFrame,
    pnrs: pd.DataFrame,
    spec: CourtSpec,
    cfg: CoverageConfig,
) -> pd.DataFrame:
    """pnrs + coverage + feature columns. A short view around each screen is used, so the
    lineups are the ones on the floor at that moment (no mix-up across substitutions)."""
    by_id = possessions.set_index("possession_id")
    rows = []
    pad = int(HZ)
    for p in pnrs.itertuples(index=False):
        r = by_id.loc[p.possession_id]
        t0 = int(p.frame)
        view = build_view(
            tracking,
            offense_team=r["offense_team_id"],
            defense_team=r["defense_team_id"],
            start_frame=t0 - pad,
            end_frame=t0 + int((cfg.window_after_screen + 1.0) * HZ),
            attack_side=int(r["attack_side"]),
            spec=spec,
        )
        f = coverage_features(view, p._asdict(), cfg)
        feats = f if f is not None and not f.get("unclear") else dict.fromkeys(FEATURES)
        rows.append({"coverage": classify_coverage(f, cfg), **feats})
    extra = pd.DataFrame(rows, index=pnrs.index, columns=["coverage", *FEATURES])
    return pd.concat([pnrs, extra], axis=1)
