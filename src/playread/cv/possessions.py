"""Possessions with player ids and ball holder from one broadcast game (milestones 1 and 2).

Glue between the cached video run (people, ball, court positions), the scorebug reads and the
tracking steps: possessions from the shot clock (tracking/clock_possessions), five ids per
team and possession (tracking/lineup), filled gaps (tracking/repair), ball holder over time
(tracking/ball_path), and which possessions are good enough to read (tracking/usable).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from playread.cv.run import TEAM_NAMES
from playread.cv.scorebug import clean_score, read_number
from playread.tracking.ball_path import BallPathConfig, holder_table
from playread.tracking.clock_possessions import (
    ClockPossessionConfig,
    attach_points,
    possessions_from_clock,
    score_events,
)
from playread.tracking.lineup import LineupConfig, possession_lineups
from playread.tracking.recover import RecoverConfig, recover_lineups
from playread.tracking.repair import RepairConfig, repair_players
from playread.tracking.usable import UsableConfig, usable_table

BOX = ["x0", "y0", "x1", "y1"]


@dataclass(frozen=True)
class VideoPossessionConfig:
    team_split_window: int = 7  # frames: jersey votes that cut a track at a team change
    feet_only: bool = True  # keep players cut by the side of the picture
    foot_raise: float = 0.055  # foot point of the tracking run (configs/foot_error.yaml)
    clock: ClockPossessionConfig = field(default_factory=ClockPossessionConfig)
    lineup: LineupConfig = field(default_factory=LineupConfig)
    recover: RecoverConfig = field(default_factory=RecoverConfig)
    repair: RepairConfig = field(default_factory=RepairConfig)
    ball: BallPathConfig = field(default_factory=BallPathConfig)
    usable: UsableConfig = field(default_factory=UsableConfig)


def read_scorebug(crops: dict[str, np.ndarray], templates: dict[str, np.ndarray]) -> pd.DataFrame:
    """crops: frame, fps, shot, score_left, score_right (scripts/bug_crops.py) -> t, the three
    numbers as read, and the cleaned scores (`_c`)."""
    t = crops["frame"] / float(crops["fps"])
    out = pd.DataFrame({"t": t})
    for key in ("shot", "score_left", "score_right"):
        kind = "shot" if key == "shot" else "score"
        g, lab = templates[f"{kind}_glyphs"], templates[f"{kind}_labels"]
        out[key] = [read_number(c, kind, g, lab) for c in crops[key]]
    for key in ("score_left", "score_right"):
        out[f"{key}_c"] = clean_score(out[key].to_numpy(), t)
    return out


def build_possessions(
    reads: pd.DataFrame,
    tracking: pd.DataFrame,
    runs: pd.DataFrame,
    attacks: pd.DataFrame,
    score_teams: dict[str, str],
    cfg: ClockPossessionConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (possessions with points, score changes with the possession they belong to)."""
    poss = possessions_from_clock(reads, tracking, runs, attacks, cfg)
    return attach_points(poss, score_events(reads, score_teams), cfg)


def track_possessions(
    players: pd.DataFrame,
    balls: pd.DataFrame,
    poss: pd.DataFrame,
    frames: pd.DataFrame,
    people: pd.DataFrame,
    cfg: VideoPossessionConfig,
    boxes: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """players: output of cv.run.assemble_players; balls: frame, conf, box; people: frame, box
    of every person detected, players included; frames: every
    processed frame (frame, t); boxes: every player detection (frame, x, y, box), for the
    gaps of the lineup (tracking/recover; skipped when None). -> lineups (seen players, with
    boxes), repaired (gaps filled, smoothed), holders (frame, state, player, p) and usable
    (one row per possession)."""
    q = players.assign(
        entity_id=players["stitched_id"].astype(str), team_id=players["team_vote"].map(TEAM_NAMES)
    )
    lineups = possession_lineups(q, poss, cfg.lineup)
    if boxes is not None:
        lineups = recover_lineups(lineups, boxes, poss, frames, cfg.recover)
    by_id = poss.set_index("possession_id")
    holders, repaired = [], []
    for (pid, part), g in lineups.groupby(["possession_id", "part"]):
        a, b = by_id["parts"][pid][part]
        fr = frames.loc[(frames["t"] >= a) & (frames["t"] < b), ["frame", "t"]]
        off = g[g["team_id"] == by_id["offense"][pid]]
        key = dict(possession_id=pid, part=part)
        mine = off[["frame", "player", *BOX]]
        w = people[people["frame"].isin(fr["frame"])].merge(
            mine[["frame", *BOX]], how="left", indicator=True
        )
        others = w[w["_merge"] == "left_only"]
        holders.append(holder_table(mine, balls, fr, cfg.ball, others).assign(**key))
        repaired.append(repair_players(g, cfg.repair).assign(**key))
    rep = pd.concat(repaired, ignore_index=True)
    hold = pd.concat([h for h in holders if len(h)], ignore_index=True)
    use = usable_table(rep, hold, poss, frames, cfg.usable)
    return {"lineups": lineups, "repaired": rep, "holders": hold, "usable": use}


def gate_summary(usable: pd.DataFrame) -> pd.DataFrame:
    """Per attacking team, half-court possessions: how many, how many pass each condition
    alone and both, and the mean shares."""
    h = usable[usable["half_court"]]
    s = UsableConfig().min_share
    return h.groupby("offense").agg(
        half_court=("usable", "size"),
        usable=("usable", "sum"),
        attackers_pass=("attackers_ok", lambda v: int((v >= s).sum())),
        ball_pass=("ball_ok", lambda v: int((v >= s).sum())),
        mean_attackers=("attackers", "mean"),
        mean_ball_known=("ball_ok", "mean"),
    )
