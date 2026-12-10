"""TrackingFrame: the single tracking table every producer writes and plays/ consumes.

One row per entity per frame. Coordinates are meters, origin at court center,
x along the length (see CLAUDE.md). Extra columns (e.g. `period`, `game_clock`)
are allowed and passed through.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from playread.court.spec import CourtSpec

BALL = "ball"
SOURCES = frozenset({"sportvu", "cv"})


@dataclass(frozen=True)
class Column:
    name: str
    kind: str  # "str", "int", "float"
    nullable: bool = False


COLUMNS: tuple[Column, ...] = (
    Column("game_id", "str"),
    Column("frame", "int"),
    Column("t", "float"),
    Column("entity_id", "str"),
    Column("team_id", "str"),
    Column("jersey", "str", nullable=True),
    Column("x", "float"),
    Column("y", "float"),
    Column("z", "float", nullable=True),
    Column("source", "str"),
    Column("conf", "float", nullable=True),
)
COLUMN_NAMES: tuple[str, ...] = tuple(c.name for c in COLUMNS)

_DTYPES = {"str": "string", "int": "int64", "float": "float64"}


class SchemaError(ValueError):
    """Raised when a DataFrame is not a valid TrackingFrame. Lists every problem found."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("invalid TrackingFrame:\n  - " + "\n  - ".join(problems))


def coerce(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with schema columns first, cast to canonical dtypes."""
    missing = [c for c in COLUMN_NAMES if c not in df.columns]
    if missing:
        raise SchemaError([f"missing columns: {missing}"])
    out = df.copy()
    for c in COLUMNS:
        out[c.name] = out[c.name].astype(_DTYPES[c.kind])
    extra = [c for c in out.columns if c not in COLUMN_NAMES]
    return out[list(COLUMN_NAMES) + extra]


def _kind_ok(s: pd.Series, kind: str) -> bool:
    if kind == "str":
        return pd.api.types.is_string_dtype(s.dtype) or s.dtype == object
    if kind == "int":
        return pd.api.types.is_integer_dtype(s.dtype)
    return pd.api.types.is_float_dtype(s.dtype)


def validate(
    df: pd.DataFrame,
    *,
    spec: CourtSpec | None = None,
    margin: float = 3.0,
) -> pd.DataFrame:
    """Check that `df` is a valid TrackingFrame; return it unchanged or raise SchemaError.

    If `spec` is given, x/y must lie within the court plus `margin` meters
    (tracking data legitimately goes a bit out of bounds: inbounds, bench, ball).
    """
    problems: list[str] = []
    missing = [c for c in COLUMN_NAMES if c not in df.columns]
    if missing:
        raise SchemaError([f"missing columns: {missing}"])

    for c in COLUMNS:
        s = df[c.name]
        if not _kind_ok(s, c.kind):
            problems.append(f"column {c.name!r} has dtype {s.dtype}, expected {c.kind}")
        if not c.nullable and s.isna().any():
            problems.append(f"column {c.name!r} has {int(s.isna().sum())} nulls")
    if problems:  # later checks assume sane dtypes
        raise SchemaError(problems)

    bad_src = set(df["source"].unique()) - SOURCES
    if bad_src:
        problems.append(f"unknown source values: {sorted(bad_src)}")

    is_ball_entity = df["entity_id"] == BALL
    is_ball_team = df["team_id"] == BALL
    if (is_ball_entity != is_ball_team).any():
        problems.append("entity_id == 'ball' must coincide with team_id == 'ball'")

    dup = df.duplicated(["game_id", "frame", "entity_id"])
    if dup.any():
        problems.append(f"{int(dup.sum())} duplicate (game_id, frame, entity_id) rows")

    t_per_frame = df.groupby(["game_id", "frame"])["t"].nunique()
    if (t_per_frame > 1).any():
        problems.append(f"{int((t_per_frame > 1).sum())} frames have more than one t")
    else:
        ft = df[["game_id", "frame", "t"]].drop_duplicates().sort_values(["game_id", "frame"])
        if (ft.groupby("game_id")["t"].diff() < 0).any():
            problems.append("t decreases while frame increases")

    for col in ("t", "x", "y"):
        if not np.isfinite(df[col].to_numpy(dtype=float)).all():
            problems.append(f"column {col!r} has non-finite values")

    conf = df["conf"].dropna()
    if ((conf < 0) | (conf > 1)).any():
        problems.append("conf must be in [0, 1]")
    sv_conf = df.loc[df["source"] == "sportvu", "conf"]
    if (sv_conf != 1.0).any():
        problems.append("conf must be 1.0 for source 'sportvu'")

    teams = df.loc[~is_ball_team].groupby("game_id")["team_id"].nunique()
    if (teams > 2).any():
        problems.append(f"more than 2 teams in game(s): {list(teams[teams > 2].index)}")

    if spec is not None:
        xl, yl = spec.half_length + margin, spec.half_width + margin
        out = (df["x"].abs() > xl) | (df["y"].abs() > yl)
        if out.any():
            problems.append(
                f"{int(out.sum())} rows outside court ±{margin} m (|x| ≤ {xl:.2f}, |y| ≤ {yl:.2f})"
            )

    if problems:
        raise SchemaError(problems)
    return df
