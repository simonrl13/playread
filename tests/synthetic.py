"""Synthetic trajectories for plays/ tests. Offense team "O" attacks +x (NBA rim at x=12.73)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from playread.data.schema import COLUMN_NAMES, coerce

HZ = 25.0
Pos = Callable[[float], tuple[float, float]]


def still(x: float, y: float) -> Pos:
    return lambda t: (x, y)


def line(p0: tuple[float, float], p1: tuple[float, float], t0: float, t1: float) -> Pos:
    def f(t: float):
        a = min(max((t - t0) / (t1 - t0), 0.0), 1.0)
        return (p0[0] + a * (p1[0] - p0[0]), p0[1] + a * (p1[1] - p0[1]))

    return f


def make_tracking(
    offense: dict[str, Pos],
    defense: dict[str, Pos],
    ball: Callable[[float], tuple[float, float, float]],
    duration: float,
    *,
    game_id: str = "g",
    clock0: float = 600.0,
    attack_side: int = 1,
) -> pd.DataFrame:
    """TrackingFrame at 25 Hz with a running game clock. Positions are given in normalized
    coordinates; attack_side=-1 rotates them so the offense attacks the -x basket."""
    rows = []
    n = int(round(duration * HZ)) + 1
    s = attack_side
    for f in range(n):
        t = f / HZ
        for team, ents in (("O", offense), ("D", defense)):
            for eid, p in ents.items():
                x, y = p(t)
                rows.append((game_id, f, t, eid, team, None, s * x, s * y, np.nan, "sportvu", 1.0))
        bx, by, bz = ball(t)
        rows.append((game_id, f, t, "ball", "ball", None, s * bx, s * by, bz, "sportvu", 1.0))
    df = pd.DataFrame(rows, columns=list(COLUMN_NAMES))
    df["period"] = 1
    df["game_clock"] = clock0 - df["t"]
    return coerce(df)


def follow(p: Pos, dz: float = 1.0) -> Callable[[float], tuple[float, float, float]]:
    return lambda t: (*p(t), dz)


def pnr_scene(*, screener_speed: float = 0.0, bh_x: float = 4.0, duration: float = 3.0):
    """Ball handler o0 dribbles along x=bh_x from y=+3 to y=-3 (2 m/s); screener o1 sets a
    screen at (4.8, 0); BH's defender d0 trails BH on the rim side and runs into o1.
    Other players stand far away. Returns (tracking, offense ids, defense ids)."""
    bh = line((bh_x, 3.0), (bh_x, -3.0), 0.0, duration)
    if screener_speed:
        scr = line((4.8, -4.0), (4.8 + screener_speed * duration, -4.0), 0.0, duration)
    else:
        scr = still(4.8, 0.0)
    offense = {
        "o0": bh,
        "o1": scr,
        "o2": still(11.5, 6.5),  # corner
        "o3": still(11.5, -6.5),
        "o4": still(2.0, -6.0),  # wing
    }

    def bhd(t):
        x, y = bh(t)
        return (x + 0.8, y)

    defense = {
        "d0": bhd,
        "d1": still(5.8, 0.0),  # screener's defender, between screener and rim
        "d2": still(10.8, 5.5),
        "d3": still(10.8, -5.5),
        "d4": still(3.5, -5.0),
    }
    return make_tracking(offense, defense, follow(bh), duration), offense, defense
