"""Team-level PnR summaries from one or more games' PnR tables (coverage + outcome)."""

from __future__ import annotations

import pandas as pd

from playread.plays.coverage import COVERAGES


def _shares(df: pd.DataFrame, by: list[str], col: str, cats) -> pd.DataFrame:
    counts = df.groupby([*by, col]).size().unstack(fill_value=0).reindex(columns=cats, fill_value=0)
    n = counts.sum(axis=1)
    shares = counts.div(n.where(n > 0), axis=0)
    shares.insert(0, "n", n)
    return shares


def coverage_by_team(pnrs: pd.DataFrame) -> pd.DataFrame:
    """Per DEFENSE team: number of PnRs defended and share of each coverage."""
    return _shares(pnrs, ["defense_team"], "coverage", list(COVERAGES))


def coverage_by_team_side(pnrs: pd.DataFrame) -> pd.DataFrame:
    """Per defense team and court side of the screen (offense's left / middle / right)."""
    return _shares(pnrs, ["defense_team", "side"], "coverage", list(COVERAGES))


def coverage_vs_ball_handler(pnrs: pd.DataFrame, min_n: int = 3) -> pd.DataFrame:
    """How each defense covered each opposing ball handler (only pairs with >= min_n)."""
    out = _shares(pnrs, ["defense_team", "ball_handler"], "coverage", list(COVERAGES))
    return out[out["n"] >= min_n]


def outcome_by_coverage(pnrs: pd.DataFrame) -> pd.DataFrame:
    """Outcome mix for each predicted coverage (all teams)."""
    cats = sorted(pnrs["outcome"].dropna().unique())
    return _shares(pnrs, ["coverage"], "outcome", cats)
