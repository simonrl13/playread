"""Possession table: the second shared schema (next to TrackingFrame).

One row per possession. Producers: play-by-play + SportVU (data/pbp.py) now, a
tracking-only segmenter for CV later. plays/ only reads these columns.

| column            | notes |
|-------------------|-------|
| game_id, possession_id | possession_id is 0..n-1 in game order |
| period            | |
| offense_team_id, defense_team_id | |
| start_reason      | period_start, def_rebound, made_fg, made_ft, turnover, other |
| end_reason        | made_fg, missed_fg, made_ft, missed_ft, turnover, period_end, other |
| terminal_type     | first FGA / turnover / FT of the possession: fga, turnover, ft, none |
| terminal_player_id| shooter / player committing the turnover (nullable) |
| start_frame       | frame of the event giving the offense the ball (rebound, basket, ...) |
| terminal_frame    | frame of the terminal action (shot release, turnover, foul), nullable |
| end_frame         | frame of the possession-ending event |
"""

from __future__ import annotations

import pandas as pd

POSSESSION_COLUMNS = (
    "game_id",
    "possession_id",
    "period",
    "offense_team_id",
    "defense_team_id",
    "start_reason",
    "end_reason",
    "terminal_type",
    "terminal_player_id",
    "start_frame",
    "terminal_frame",
    "end_frame",
)
START_REASONS = {"period_start", "def_rebound", "made_fg", "made_ft", "turnover", "other"}
END_REASONS = {"made_fg", "missed_fg", "made_ft", "missed_ft", "turnover", "period_end", "other"}
TERMINAL_TYPES = {"fga", "turnover", "ft", "none"}


def validate_possessions(df: pd.DataFrame) -> pd.DataFrame:
    problems = []
    missing = [c for c in POSSESSION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"possession table missing columns: {missing}")
    if df.duplicated(["game_id", "possession_id"]).any():
        problems.append("duplicate (game_id, possession_id)")
    if (df["offense_team_id"] == df["defense_team_id"]).any():
        problems.append("offense == defense")
    for col, allowed in (
        ("start_reason", START_REASONS),
        ("end_reason", END_REASONS),
        ("terminal_type", TERMINAL_TYPES),
    ):
        bad = set(df[col].dropna()) - allowed
        if bad:
            problems.append(f"{col} has unknown values {sorted(bad)}")
    s, t, e = df["start_frame"], df["terminal_frame"], df["end_frame"]
    if ((s > e) & s.notna() & e.notna()).any():
        problems.append("start_frame after end_frame")
    if ((t < s) & t.notna() & s.notna()).any():
        problems.append("terminal_frame before start_frame")
    if problems:
        raise ValueError("invalid possession table: " + "; ".join(problems))
    return df
