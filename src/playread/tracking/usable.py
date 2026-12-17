"""Which possessions are tracked well enough to read the play? (milestone 1 gate)

A half-court possession is usable when, over its settled time, enough attackers are tracked
and it is known who has the ball, for at least `min_share` of that time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class UsableConfig:
    min_attackers: int = 4
    min_share: float = 0.8  # of the settled time, for each of the two conditions
    min_settled_s: float = 5.0  # shorter = fast break or cut short: not a half-court play
    front_x_m: float = 2.0  # attackers' median |x| beyond this, on the attacked side = settled


def usable_table(
    lineups: pd.DataFrame,
    holders: pd.DataFrame,
    poss: pd.DataFrame,
    frames: pd.DataFrame,
    cfg: UsableConfig,
) -> pd.DataFrame:
    """lineups: possession_id, player, team_id, frame, t, x (tracking.lineup). holders:
    frame, state ('held' / 'air' / 'other' / 'unknown'), player (who holds it). frames: every
    processed frame (frame, t), so moments without any tracking count as missing. `poss` needs
    possession_id, offense, side, parts. -> per possession: settled_s, attackers_ok,
    ball_ok (shares of settled time), attackers (mean), usable."""
    fr = frames.sort_values("t")
    ft, fi = fr["t"].to_numpy(float), fr["frame"].to_numpy()
    step = float(np.median(np.diff(ft)))
    h = holders.drop_duplicates("frame").set_index("frame")
    by = dict(tuple(lineups.groupby("possession_id")))
    rows = []
    for p in poss.itertuples():
        want = np.concatenate([fi[(ft >= a) & (ft < b)] for a, b in p.parts])
        g = by.get(p.possession_id)
        row = dict(possession_id=p.possession_id, offense=p.offense, settled_s=0.0)
        if g is not None and len(want):
            off = g[g["team_id"] == p.offense].groupby("frame")
            n = off["player"].nunique().reindex(want, fill_value=0)
            mx = off["x"].median().reindex(want).ffill().bfill()
            settled = (mx * p.side > cfg.front_x_m).to_numpy()
            st = h["state"].reindex(want).fillna("unknown").to_numpy()
            pl = h["player"].reindex(want)
            ours = pl.astype("string").str.startswith(str(p.offense) + ":").fillna(False)
            ball = ((st == "held") & ours.to_numpy(bool)) | (st == "air")
            if settled.any():
                row |= dict(
                    settled_s=float(settled.sum() * step),
                    attackers_ok=float((n.to_numpy()[settled] >= cfg.min_attackers).mean()),
                    attackers=float(n.to_numpy()[settled].mean()),
                    ball_ok=float(ball[settled].mean()),
                )
        rows.append(row)
    d = pd.DataFrame(rows)
    d["half_court"] = d["settled_s"] >= cfg.min_settled_s
    d["usable"] = (
        d["half_court"] & (d["attackers_ok"] >= cfg.min_share) & (d["ball_ok"] >= cfg.min_share)
    )
    return d
