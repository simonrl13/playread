"""Possession-level analysis: attack direction, gaining possession, and classification
into transition / early_offense / halfcourt. Screens are detected on non-transition
possessions only and tagged with the possession type.

Inputs: TrackingFrame + Possession table (any producer). Thresholds: configs/possessions.yaml
and configs/screens.yaml.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from playread.court.spec import CourtSpec
from playread.data.schema import BALL
from playread.plays.defense import match_defenders
from playread.plays.screens import SCREEN_COLUMNS, ScreenConfig, detect_screens
from playread.plays.view import HZ, PossessionView, ball_holder, build_view

TYPES = ("transition", "early_offense", "halfcourt", "other", "unknown")


@dataclass(frozen=True)
class BallControlConfig:
    max_dist: float = 1.0
    max_ball_z: float = 2.5


@dataclass(frozen=True)
class TransitionConfig:
    max_time_to_action: float = 7.0
    max_defenders_back: int = 4
    between_tolerance: float = 0.0


@dataclass(frozen=True)
class EarlyOffenseConfig:
    max_first_screen_time: float = 10.0
    on_ball_only: bool = False


@dataclass(frozen=True)
class PossessionConfig:
    ball_control: BallControlConfig = field(default_factory=BallControlConfig)
    transition: TransitionConfig = field(default_factory=TransitionConfig)
    early_offense: EarlyOffenseConfig = field(default_factory=EarlyOffenseConfig)
    min_tracking_coverage: float = 0.9
    attack_side_min_agreement: float = 0.8


# --- attack direction -----------------------------------------------------------------


def infer_attack_sides(
    tracking: pd.DataFrame, possessions: pd.DataFrame, min_agreement: float = 0.8
) -> pd.Series:
    """+1 / -1 per possession: the basket the offense attacks, in raw court coordinates.

    Per possession: the side of the ball at a shot release (shots are taken in the
    frontcourt even on fast breaks, when trailers are still in the backcourt), otherwise
    the side where the offense stands at its terminal action (or end). The majority per
    (period, offense team) is then used for every possession of that group.
    """
    by_frame = tracking.set_index("frame")
    votes = []
    for r in possessions.itertuples():
        f = r.terminal_frame if pd.notna(r.terminal_frame) else r.end_frame
        if pd.isna(f) or int(f) not in by_frame.index:
            votes.append(np.nan)
            continue
        at = by_frame.loc[[int(f)]]
        ball = at.loc[at["entity_id"] == BALL, "x"]
        if r.terminal_type == "fga" and len(ball):
            votes.append(np.sign(ball.iloc[0]))
            continue
        x = at.loc[at["team_id"] == r.offense_team_id, "x"]
        votes.append(np.sign(x.mean()) if len(x) else np.nan)
    v = pd.Series(votes, index=possessions.index)
    key = [possessions["period"], possessions["offense_team_id"]]
    majority = v.groupby(key).transform(lambda s: np.sign(s.sum()) if s.notna().any() else np.nan)
    agree = (v == majority)[v.notna()].mean() if v.notna().any() else np.nan
    if pd.notna(agree) and agree < min_agreement:
        warnings.warn(f"attack side agreement only {agree:.0%}", stacklevel=2)
    return majority.fillna(1).astype(int).rename("attack_side")


# --- per-possession metrics ------------------------------------------------------------


def gain_index(view: PossessionView, cfg: BallControlConfig) -> int | None:
    """First index where an offensive player controls the ball."""
    team, _ = ball_holder(view, cfg.max_dist, cfg.max_ball_z)
    hit = np.flatnonzero(team == "off")
    return int(hit[0]) if len(hit) else None


def live_coverage(view: PossessionView, i0: int, i1: int) -> float:
    """Fraction of 25 Hz frames present between indices i0..i1 while the game clock runs.
    SportVU drops dead-ball time; only gaps during live play count against coverage."""
    if i1 <= i0:
        return 1.0
    expected = (view.elapsed[i1] - view.elapsed[i0]) * HZ + 1
    t_span = (view.t[i1] - view.t[i0]) * HZ + 1
    n = i1 - i0 + 1
    # Live time can't exceed wall time; when the clock is stopped use wall time.
    expected = min(max(expected, 1.0), t_span)
    return float(min(1.0, n / expected))


def defenders_back(view: PossessionView, i: int, tol: float = 0.0) -> int:
    """Defenders closer to the attacked rim than the ball at index i."""
    ball = view.ball[i, :2]
    if np.isnan(ball).any():
        return -1
    d_ball = np.hypot(*(ball - view.rim))
    d_def = np.hypot(*(view.deff[i] - view.rim).T)
    return int(np.sum(d_def < d_ball + tol))


def classify_possessions(
    tracking: pd.DataFrame,
    possessions: pd.DataFrame,
    spec: CourtSpec,
    pcfg: PossessionConfig,
    scfg: ScreenConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (possessions + classification columns, screens table)."""
    poss = possessions.copy()
    poss["attack_side"] = infer_attack_sides(tracking, poss, pcfg.attack_side_min_agreement)
    cols = {
        k: []
        for k in (
            "gain_frame",
            "time_to_action",
            "defenders_back",
            "first_screen_time",
            "n_screens",
            "n_ball_screens",
            "coverage",
            "possession_type",
        )
    }
    all_screens = []
    for r in poss.itertuples():
        res = _classify_one(tracking, r, spec, pcfg, scfg)
        for k in cols:
            cols[k].append(res[k])
        if res["screens"] is not None and len(res["screens"]):
            sc = res["screens"].copy()
            sc.insert(0, "possession_id", r.possession_id)
            sc.insert(0, "game_id", r.game_id)
            sc["offense_team_id"] = r.offense_team_id
            sc["possession_type"] = res["possession_type"]
            all_screens.append(sc)
    for k, v in cols.items():
        poss[k] = v
    poss["gain_frame"] = poss["gain_frame"].astype("Int64")
    screen_cols = ["game_id", "possession_id", *SCREEN_COLUMNS, "offense_team_id"]
    screens = (
        pd.concat(all_screens, ignore_index=True)
        if all_screens
        else pd.DataFrame(columns=[*screen_cols, "possession_type"])
    )
    return poss, screens


def _classify_one(tracking, r, spec, pcfg: PossessionConfig, scfg: ScreenConfig) -> dict:
    out = dict.fromkeys(
        ("gain_frame", "time_to_action", "defenders_back", "first_screen_time"), np.nan
    )
    out.update(n_screens=0, n_ball_screens=0, coverage=np.nan, screens=None)
    if pd.isna(r.start_frame) or pd.isna(r.end_frame):
        out["possession_type"] = "unknown"
        return out
    view = build_view(
        tracking,
        offense_team=r.offense_team_id,
        defense_team=r.defense_team_id,
        start_frame=int(r.start_frame),
        end_frame=int(r.end_frame),
        attack_side=int(r.attack_side),
        spec=spec,
    )
    if len(view.off_ids) < 5 or len(view.def_ids) < 5:
        out["possession_type"] = "unknown"
        return out
    gi = gain_index(view, pcfg.ball_control)
    if gi is None:
        out["possession_type"] = "unknown"
        return out
    out["gain_frame"] = int(view.frames[gi])
    has_terminal = r.terminal_type != "none" and pd.notna(r.terminal_frame)
    ti = max(view.index_of(int(r.terminal_frame)), gi) if has_terminal else len(view.frames) - 1
    out["coverage"] = live_coverage(view, gi, ti)
    if out["coverage"] < pcfg.min_tracking_coverage:
        out["possession_type"] = "unknown"
        return out
    if not has_terminal:
        out["possession_type"] = "other"
        return out
    out["time_to_action"] = float(view.elapsed[ti] - view.elapsed[gi])
    back = defenders_back(view, ti, pcfg.transition.between_tolerance)
    out["defenders_back"] = back
    tc = pcfg.transition
    if out["time_to_action"] <= tc.max_time_to_action and 0 <= back <= tc.max_defenders_back:
        out["possession_type"] = "transition"
        return out
    assign = match_defenders(view, scfg.defender_matching)
    screens = detect_screens(
        view,
        scfg,
        holder_max_dist=pcfg.ball_control.max_dist,
        holder_max_z=pcfg.ball_control.max_ball_z,
        first_index=gi,
        assign=assign,
    )
    if len(screens):
        screens["elapsed"] = screens["elapsed"] - float(view.elapsed[gi])  # since gain
    out["screens"] = screens
    out["n_screens"] = len(screens)
    out["n_ball_screens"] = int(screens["on_ball"].sum()) if len(screens) else 0
    counted = screens[screens["on_ball"]] if pcfg.early_offense.on_ball_only else screens
    first = float(counted["elapsed"].min()) if len(counted) else np.nan
    out["first_screen_time"] = first
    early = pd.notna(first) and first <= pcfg.early_offense.max_first_screen_time
    out["possession_type"] = "early_offense" if early else "halfcourt"
    return out


def transition_rates(possessions: pd.DataFrame) -> pd.DataFrame:
    """Per offense team: possession counts by type and transition rate
    (transition / classified possessions; 'other' and 'unknown' excluded)."""
    classified = possessions[possessions["possession_type"].isin(TYPES[:3])]
    counts = (
        classified.groupby(["offense_team_id", "possession_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(TYPES[:3]), fill_value=0)
    )
    counts["classified"] = counts.sum(axis=1)
    counts["transition_rate"] = counts["transition"] / counts["classified"]
    excluded = possessions[~possessions["possession_type"].isin(TYPES[:3])]
    counts["excluded"] = excluded.groupby("offense_team_id").size().reindex(counts.index)
    counts["excluded"] = counts["excluded"].fillna(0).astype(int)
    return counts.reset_index()
