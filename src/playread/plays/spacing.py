"""Spacing of the five attackers in settled half-court offense, from a TrackingFrame.

- spacing: mean distance between the attackers, over the 10 pairs (m)
- area: area of the convex hull of the five (m2)
- nearest: mean distance from each attacker to the closest teammate (m)

Which team attacks needs no possession table: when all ten players are in one half, it is the
team that attacks that basket in that period (`attack_table`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError

from playread.data.schema import BALL


@dataclass(frozen=True)
class SpacingConfig:
    players_per_team: int = 5
    settle_s: float = 3.0
    max_gap_s: float = 2.0
    min_attack_s: float = 1.0
    min_separation_m: float = 0.3


def spacing_metrics(xy: np.ndarray) -> dict[str, float]:
    """(n, 2) positions of the attackers -> spacing, area, nearest (and the closest pair)."""
    xy = np.asarray(xy, float)
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    pairs = d[np.triu_indices(len(xy), 1)]
    np.fill_diagonal(d, np.inf)
    try:
        area = float(ConvexHull(xy).volume)  # 2D: volume is the area
    except QhullError:  # all in one line
        area = 0.0
    return {
        "spacing": float(pairs.mean()),
        "area": area,
        "nearest": float(d.min(axis=1).mean()),
        "closest_pair": float(pairs.min()),
    }


def attack_table(tracking: pd.DataFrame, holders: pd.DataFrame) -> pd.DataFrame:
    """Basket (+1 / -1) each team attacks per half of the game, from who holds the ball when
    everyone is in one half. `tracking` needs `period`; `holders`: frame, team_id (the team
    with the ball). -> team_id, half (1 / 2), side, agreement (share of the ball-holder
    moments that fit; near 0.5 means the direction is a guess)."""
    side = _one_half(tracking)
    d = holders.dropna(subset=["team_id"]).merge(side, on="frame")
    d["half"] = np.where(d["period"] <= 2, 1, 2)
    teams = sorted(t for t in tracking["team_id"].unique() if t != BALL)
    # +1 for every moment that says teams[0] attacks +x in the first half
    vote = d["side"] * np.where(d["team_id"] == teams[0], 1, -1) * np.where(d["half"] == 1, 1, -1)
    s = 1 if vote.sum() >= 0 else -1
    rows = [
        {"team_id": t, "half": h, "side": s * a * b}
        for t, a in zip(teams, (1, -1), strict=True)
        for h, b in ((1, 1), (2, -1))
    ]
    return pd.DataFrame(rows).assign(agreement=float((vote == s).mean()) if len(d) else np.nan)


def _one_half(tracking: pd.DataFrame) -> pd.DataFrame:
    """Frames with every tracked player in the same half -> frame, t, period, side."""
    p = tracking[(tracking["team_id"] != BALL) & tracking["period"].notna()]
    g = p.groupby("frame").agg(
        t=("t", "first"), period=("period", "first"), lo=("x", "min"), hi=("x", "max")
    )
    g["side"] = np.where(g["lo"] >= 0, 1, np.where(g["hi"] <= 0, -1, 0))
    return g[g["side"] != 0].reset_index()[["frame", "t", "period", "side"]]


def spacing_frames(
    tracking: pd.DataFrame, attacks: pd.DataFrame, cfg: SpacingConfig
) -> pd.DataFrame:
    """One row per usable moment: frame, t, period, offense, attack_id and the metrics."""
    s = _one_half(tracking).sort_values("t")
    s["half"] = np.where(s["period"] <= 2, 1, 2)
    s = s.merge(attacks.rename(columns={"team_id": "offense"}), on=["half", "side"])
    s = s.sort_values("t").reset_index(drop=True)
    new = (s["offense"] != s["offense"].shift()) | (s["period"] != s["period"].shift())
    new |= s["t"].diff() > cfg.max_gap_s
    s["attack_id"] = new.cumsum()
    s = s[s["t"] - s.groupby("attack_id")["t"].transform("min") >= cfg.settle_s]
    p = tracking[(tracking["team_id"] != BALL) & tracking["frame"].isin(s["frame"])]
    n = p.groupby(["frame", "team_id"]).size().unstack(fill_value=0)
    full = n.index[(n == cfg.players_per_team).all(axis=1) & (n.shape[1] == 2)]
    s = s[s["frame"].isin(full)]
    att = p.merge(s[["frame", "offense"]], on="frame")
    att = att[att["team_id"] == att["offense"]]
    m = {f: spacing_metrics(g[["x", "y"]].to_numpy()) for f, g in att.groupby("frame")}
    if not m:
        return s.iloc[:0].assign(spacing=[], area=[], nearest=[], closest_pair=[])
    out = s.merge(pd.DataFrame.from_dict(m, orient="index"), left_on="frame", right_index=True)
    out = out[out["closest_pair"] >= cfg.min_separation_m]
    return out.drop(columns=["half", "agreement"]).reset_index(drop=True)


def per_attack(frames: pd.DataFrame, step_s: float, cfg: SpacingConfig) -> pd.DataFrame:
    """Median of each metric per attack (moments inside an attack are not independent).
    `step_s`: seconds between tracking frames."""
    g = frames.groupby(["attack_id", "offense", "period"])
    out = g[["spacing", "area", "nearest"]].median()
    out["t"], out["seconds"] = g["t"].min(), g.size() * step_s
    return out[out["seconds"] >= cfg.min_attack_s - 1e-9].reset_index()


def team_summary(attacks: pd.DataFrame, n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Median over attacks per team, with a 95% bootstrap interval over attacks."""
    rng = np.random.default_rng(seed)
    rows = []
    for team, g in attacks.groupby("offense"):
        row = {"team_id": team, "attacks": len(g), "seconds": float(g["seconds"].sum())}
        for c in ("spacing", "area", "nearest"):
            v = g[c].to_numpy()
            b = np.median(v[rng.integers(0, len(v), (n_boot, len(v)))], axis=1)
            row |= {c: float(np.median(v))}
            row |= {
                f"{c}_lo": float(np.quantile(b, 0.025)),
                f"{c}_hi": float(np.quantile(b, 0.975)),
            }
        rows.append(row)
    return pd.DataFrame(rows)
