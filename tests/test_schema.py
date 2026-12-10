import numpy as np
import pandas as pd
import pytest

from playread.court import FIBA
from playread.data.schema import COLUMN_NAMES, SchemaError, coerce, validate


def make_frames(n_frames: int = 3) -> pd.DataFrame:
    """Two players (one per team) + ball over a few frames at 25 Hz."""
    rows = []
    for f in range(n_frames):
        t = f / 25
        rows.append(("g1", f, t, "p1", "A", "7", -1.0 + f * 0.1, 0.5, np.nan, "sportvu", 1.0))
        rows.append(("g1", f, t, "p2", "B", "11", 2.0, -1.0, np.nan, "sportvu", 1.0))
        rows.append(("g1", f, t, "ball", "ball", None, 0.0, 0.0, 2.5, "sportvu", 1.0))
    return coerce(pd.DataFrame(rows, columns=list(COLUMN_NAMES)))


def problems_of(df, **kw) -> list[str]:
    with pytest.raises(SchemaError) as e:
        validate(df, **kw)
    return e.value.problems


def test_valid_frame_passes():
    df = make_frames()
    assert validate(df, spec=FIBA) is df


def test_coerce_orders_columns_and_keeps_extras():
    df = make_frames()
    df["period"] = 1
    out = coerce(df[["period", *reversed(COLUMN_NAMES)]])
    assert list(out.columns) == [*COLUMN_NAMES, "period"]
    assert out["frame"].dtype == "int64"


def test_missing_column():
    df = make_frames().drop(columns=["team_id"])
    assert "missing columns" in problems_of(df)[0]


def test_null_in_required_column():
    df = make_frames()
    df.loc[0, "x"] = np.nan
    assert any("'x' has 1 nulls" in p for p in problems_of(df))


def test_wrong_dtype():
    df = make_frames()
    df["frame"] = df["frame"].astype(float)
    assert any("'frame'" in p and "expected int" in p for p in problems_of(df))


def test_unknown_source():
    df = make_frames()
    df["source"] = "synergy"
    assert any("unknown source" in p for p in problems_of(df))


def test_ball_entity_team_mismatch():
    df = make_frames()
    df.loc[df["entity_id"] == "ball", "team_id"] = "A"
    assert any("'ball'" in p for p in problems_of(df))


def test_duplicate_rows():
    df = make_frames()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    assert any("duplicate" in p for p in problems_of(df))


def test_inconsistent_t_within_frame():
    df = make_frames()
    df.loc[0, "t"] = 99.0
    assert any("more than one t" in p for p in problems_of(df))


def test_t_decreasing():
    df = make_frames()
    df.loc[df["frame"] == 2, "t"] = -1.0
    assert any("t decreases" in p for p in problems_of(df))


def test_conf_range_and_sportvu_conf():
    df = make_frames()
    df.loc[0, "conf"] = 1.5
    probs = problems_of(df)
    assert any("[0, 1]" in p for p in probs)
    assert any("1.0 for source 'sportvu'" in p for p in probs)


def test_cv_conf_may_be_null_and_below_one():
    df = make_frames()
    df["source"] = "cv"
    df["conf"] = 0.4
    df.loc[0, "conf"] = np.nan
    validate(df)


def test_more_than_two_teams():
    df = make_frames()
    df.loc[0, "team_id"] = "C"
    assert any("more than 2 teams" in p for p in problems_of(df))


def test_out_of_bounds_only_checked_with_spec():
    df = make_frames()
    df.loc[0, "x"] = 20.0  # FIBA half-length is 14 m
    validate(df)  # no spec -> no bounds check
    assert any("outside court" in p for p in problems_of(df, spec=FIBA, margin=3.0))
    validate(df, spec=FIBA, margin=6.5)


def test_reports_all_problems_at_once():
    df = make_frames()
    df["source"] = "synergy"
    df.loc[0, "conf"] = -0.1
    assert len(problems_of(df)) >= 2
