"""One video possession (milestone 1-2 outputs) -> PossessionView for plays/.

Inputs are the possession tables of `cv.possessions.track_possessions`: `repaired` (five ids
per team, gaps filled, court meters at the video rate) and `holders` (who holds the ball).
Players are resampled to 25 Hz and the ball is put at the holder's position while held, so
the plays/ code runs unchanged (as for SportVU).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from playread.court.spec import CourtSpec
from playread.plays.view import PossessionView, build_view
from playread.tracking.windows import ball_rows_25hz, resample_25hz


def possession_view(
    repaired: pd.DataFrame,
    holders: pd.DataFrame,
    poss: pd.Series,
    spec: CourtSpec,
    game_id: str = "",
) -> PossessionView | None:
    """poss: one row of poss.parquet (possession_id, offense, defense, side). Each live part
    is resampled on its own (no interpolation across a clock stop)."""
    pid = poss["possession_id"] if "possession_id" in poss else poss.name
    r = repaired[repaired["possession_id"] == pid]
    if r.empty:
        return None
    r = r.rename(columns={"player": "entity_id"}).assign(
        game_id=game_id, z=np.nan, source="cv", conf=np.nan, jersey=None
    )
    parts = [resample_25hz(g) for _, g in r.groupby("part")]
    t25 = pd.concat([p for p in parts if len(p)], ignore_index=True) if parts else r.iloc[0:0]
    # two live stretches can share their boundary frame on the 25 Hz grid: keep one row
    t25 = t25.drop_duplicates(["frame", "entity_id"])
    if t25.empty:
        return None
    h = holders[holders["possession_id"] == pid].rename(columns={"player": "holder"})
    ball = ball_rows_25hz(h, t25).drop(columns="holder")
    tf = pd.concat([t25, ball], ignore_index=True)
    return build_view(
        tf,
        offense_team=poss["offense"],
        defense_team=poss["defense"],
        start_frame=int(tf["frame"].min()),
        end_frame=int(tf["frame"].max()),
        attack_side=int(poss["side"]),
        spec=spec,
    )
