"""Possession-level analysis: attack direction, gaining possession, "defense set", and
classification into transition / early_offense / halfcourt (plus backcourt / other /
unknown). Screens are detected on non-transition possessions only and tagged with the
possession type.

The criterion is whether the DEFENSE IS SET, not elapsed time:
  transition    = shot / turnover / foul before the defense is set, or a numbers advantage
                  (fewer than 5 defenders behind the ball) when the ball crosses half court
  early_offense = first on-ball screen before the defense is set
  halfcourt     = everything else
  backcourt     = possession ends before the ball crosses half court (excluded from rates)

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
from playread.plays.view import HZ, PossessionView, ball_holder, build_view, speeds

TYPES = ("transition", "early_offense", "halfcourt", "backcourt", "other", "unknown")
CLASSIFIED = TYPES[:3]


@dataclass(frozen=True)
class BallControlConfig:
    max_dist: float = 1.0
    max_ball_z: float = 2.5


@dataclass(frozen=True)
class DefenseSetConfig:
    arc_margin: float = 2.0  # m beyond the 3pt radius (rim distance) every defender must be inside
    half_court_margin: float = 0.0  # m; defenders must have x >= this (own half is x >= 0)
    max_mean_speed: float = 1.5  # m/s, mean over the 5 defenders
    hold_s: float = 1.0  # game seconds the condition must hold


@dataclass(frozen=True)
class TransitionConfig:
    max_defenders_back_at_crossing: int = 4  # fewer than 5 behind the ball = numbers advantage
    behind_tolerance: float = 0.5  # m; "behind the ball" = x > ball x - tol (same for attackers)
    attackers_at_least_defenders: bool = True  # advantage also needs attackers >= defenders
    max_action_after_crossing_s: float | None = 6.0  # advantage must be used; None = no limit


@dataclass(frozen=True)
class EarlyOffenseConfig:
    on_ball_only: bool = True  # only ball screens count as the "first screen"


@dataclass(frozen=True)
class PossessionConfig:
    ball_control: BallControlConfig = field(default_factory=BallControlConfig)
    defense_set: DefenseSetConfig = field(default_factory=DefenseSetConfig)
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
    """Defenders behind the ball (nearer the attacked baseline: x > ball x - tol) at index i."""
    bx = view.ball[i, 0]
    if np.isnan(bx):
        return -1
    return int(np.sum(view.deff[i, :, 0] > bx - tol))


def attackers_ahead(view: PossessionView, i: int, tol: float = 0.0) -> int:
    """Offensive players level with or ahead of the ball (x > ball x - tol), ball handler incl."""
    bx = view.ball[i, 0]
    if np.isnan(bx):
        return -1
    return int(np.sum(view.off[i, :, 0] > bx - tol))


def crossing_index(view: PossessionView, gi: int, cfg: BallControlConfig) -> int | None:
    """First index >= gi where the offense holds the ball in the frontcourt (x >= 0); the
    first frame with the ball there if it is never held (e.g. a pass straight to a tip).
    gi itself if the possession was gained there; None if the ball never crosses."""
    team, _ = ball_holder(view, cfg.max_dist, cfg.max_ball_z)
    front = view.ball[gi:, 0] >= 0
    held = np.flatnonzero(front & (team[gi:] == "off"))
    if front[0] or len(held):
        return gi if front[0] else gi + int(held[0])
    hit = np.flatnonzero(front)
    return gi + int(hit[0]) if len(hit) else None


def defense_set_mask(view: PossessionView, spec: CourtSpec, cfg: DefenseSetConfig) -> np.ndarray:
    """Per frame: all defenders in their own half, inside the 3pt arc + margin, and slow."""
    d = view.deff
    if d.shape[1] == 0:
        return np.zeros(len(view.frames), bool)
    in_half = (d[..., 0] >= cfg.half_court_margin).all(axis=1)
    r = np.hypot(d[..., 0] - view.rim[0], d[..., 1] - view.rim[1])
    inside = (r <= spec.three_pt_radius + cfg.arc_margin).all(axis=1)
    slow = speeds(d, view.t).mean(axis=1) < cfg.max_mean_speed
    return in_half & inside & slow  # NaN positions compare False -> not set


def defense_set_index(
    view: PossessionView, spec: CourtSpec, cfg: DefenseSetConfig, first_index: int = 0
) -> int | None:
    """Index where the defense becomes set: start of the first run (from first_index on)
    in which defense_set_mask holds for hold_s game seconds. None if never."""
    ok = defense_set_mask(view, spec, cfg)
    start = None
    for i in range(first_index, len(ok)):
        if not ok[i]:
            start = None
            continue
        if start is None:
            start = i
        if view.elapsed[i] - view.elapsed[start] >= cfg.hold_s - 1e-9:
            return start
    return None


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
            "crossing_time",
            "defenders_back",
            "attackers_ahead",
            "defense_set_time",
            "defense_set_frame",
            "first_screen_time",
            "n_screens",
            "n_ball_screens",
            "coverage",
            "possession_type",
            "transition_reason",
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
    for c in ("gain_frame", "defense_set_frame"):
        poss[c] = poss[c].astype("Int64")
    screen_cols = ["game_id", "possession_id", *SCREEN_COLUMNS, "offense_team_id"]
    screens = (
        pd.concat(all_screens, ignore_index=True)
        if all_screens
        else pd.DataFrame(columns=[*screen_cols, "possession_type"])
    )
    return poss, screens


def _view(tracking, r, spec, start: int, end: int) -> PossessionView:
    return build_view(
        tracking,
        offense_team=r.offense_team_id,
        defense_team=r.defense_team_id,
        start_frame=start,
        end_frame=end,
        attack_side=int(r.attack_side),
        spec=spec,
    )


def _classify_one(tracking, r, spec, pcfg: PossessionConfig, scfg: ScreenConfig) -> dict:
    out = dict.fromkeys(
        (
            "gain_frame",
            "time_to_action",
            "crossing_time",
            "defenders_back",
            "attackers_ahead",
            "defense_set_time",
            "defense_set_frame",
            "first_screen_time",
        ),
        np.nan,
    )
    out.update(n_screens=0, n_ball_screens=0, coverage=np.nan, screens=None, transition_reason="")
    if pd.isna(r.start_frame) or pd.isna(r.end_frame):
        out["possession_type"] = "unknown"
        return out
    has_terminal = r.terminal_type != "none" and pd.notna(r.terminal_frame)
    # Classification only looks at gain -> first action (+1 s). Possessions that continue
    # after an offensive rebound can contain a dead ball and substitutions; a lineup taken
    # over the whole possession would then mix up players.
    end = int(r.end_frame)
    if has_terminal:
        end = min(end, int(r.terminal_frame) + int(HZ))
    view = _view(tracking, r, spec, int(r.start_frame), end)
    if len(view.off_ids) < 5 or len(view.def_ids) < 5:
        out["possession_type"] = "unknown"
        return out
    gi = gain_index(view, pcfg.ball_control)
    if gi is None:
        out["possession_type"] = "unknown"
        return out
    out["gain_frame"] = int(view.frames[gi])
    ti = max(view.index_of(int(r.terminal_frame)), gi) if has_terminal else len(view.frames) - 1
    out["coverage"] = live_coverage(view, gi, ti)
    if out["coverage"] < pcfg.min_tracking_coverage:
        out["possession_type"] = "unknown"
        return out
    if not has_terminal:
        out["possession_type"] = "other"
        return out
    since = lambda i: float(view.elapsed[i] - view.elapsed[gi])  # noqa: E731
    out["time_to_action"] = since(ti)
    si = defense_set_index(view, spec, pcfg.defense_set, first_index=gi)
    set_t = since(si) if si is not None else np.inf
    out["defense_set_time"] = set_t if si is not None else np.nan
    out["defense_set_frame"] = int(view.frames[si]) if si is not None else np.nan
    ci = crossing_index(view, gi, pcfg.ball_control)
    if ci is None or ci > ti:
        out["possession_type"] = "backcourt"
        return out
    out["crossing_time"] = since(ci)
    numbers = _numbers_advantage(view, gi, ci, ti, pcfg.transition, out)  # fills columns
    before_set = out["time_to_action"] < set_t
    if before_set or numbers:
        out["transition_reason"] = "+".join(
            k for k, on in (("before_set", before_set), ("numbers", numbers)) if on
        )
        out["possession_type"] = "transition"
        return out
    # Screens: the whole possession (second chances included).
    full = _view(tracking, r, spec, int(r.start_frame), int(r.end_frame))
    gf = full.index_of(out["gain_frame"])
    screens = detect_screens(
        full,
        scfg,
        holder_max_dist=pcfg.ball_control.max_dist,
        holder_max_z=pcfg.ball_control.max_ball_z,
        first_index=gf,
        assign=match_defenders(full, scfg.defender_matching),
    )
    if len(screens):
        screens["elapsed"] = screens["elapsed"] - float(full.elapsed[gf])  # since gain
    out["screens"] = screens
    out["n_screens"] = len(screens)
    out["n_ball_screens"] = int(screens["on_ball"].sum()) if len(screens) else 0
    counted = screens[screens["on_ball"]] if pcfg.early_offense.on_ball_only else screens
    first = float(counted["elapsed"].min()) if len(counted) else np.nan
    out["first_screen_time"] = first
    early = pd.notna(first) and first < set_t
    out["possession_type"] = "early_offense" if early else "halfcourt"
    return out


def _numbers_advantage(view, gi: int, ci: int, ti: int, tc: TransitionConfig, out: dict) -> bool:
    """Numbers advantage when the ball crosses half court (fills defenders_back /
    attackers_ahead in `out`). False when gained in the frontcourt: there is no crossing."""
    if ci == gi:
        return False
    back = defenders_back(view, ci, tc.behind_tolerance)
    ahead = attackers_ahead(view, ci, tc.behind_tolerance)
    out["defenders_back"], out["attackers_ahead"] = back, ahead
    if not 0 <= back <= tc.max_defenders_back_at_crossing:
        return False
    if tc.attackers_at_least_defenders and ahead < back:
        return False
    used = float(view.elapsed[ti] - view.elapsed[ci])
    return tc.max_action_after_crossing_s is None or used <= tc.max_action_after_crossing_s


def transition_rates(possessions: pd.DataFrame) -> pd.DataFrame:
    """Per offense team: possession counts by type and transition rate
    (transition / classified possessions; backcourt, other and unknown excluded)."""
    teams = sorted(possessions["offense_team_id"].unique())
    classified = possessions[possessions["possession_type"].isin(CLASSIFIED)]
    counts = (
        classified.groupby(["offense_team_id", "possession_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=teams, columns=list(CLASSIFIED), fill_value=0)
    )
    counts.index.name = "offense_team_id"
    counts["classified"] = counts.sum(axis=1)
    counts["transition_rate"] = counts["transition"] / counts["classified"].where(
        counts["classified"] > 0
    )
    excluded = possessions[~possessions["possession_type"].isin(CLASSIFIED)]
    counts["excluded"] = excluded.groupby("offense_team_id").size().reindex(teams).fillna(0)
    counts["excluded"] = counts["excluded"].astype(int)
    return counts.reset_index()
