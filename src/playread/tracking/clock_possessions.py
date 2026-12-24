"""Possessions from broadcast video: shot clock + score (scorebug) + the basket being attacked.

A reset of the shot clock to 24 means the other team has the ball, or the same team got a new
24 s. The half of the court where the players are says which of the two it is, and which team
attacks (each team attacks one basket per half of the game). Live play only (clock-running
stretches); a stoppage does not end a possession.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ClockPossessionConfig:
    reset_min: int = 24  # a jump up to at least this = full reset (14 = offensive rebound)
    reset_jump: int = 2  # smallest upward jump that is a reset, not a misread
    side_x_m: float = 2.0  # players' median x beyond this = play is in that half
    flip_s: float = 2.0  # play on the other side this long without a reset = new possession
    cross_s: float = 4.0  # ignore this much after a reset when judging the side
    # a side change ends the old possession where the shot clock last started (from a full
    # reset or from standing at 24) up to this long before it; the new one still starts when
    # the players cross. 0 = off
    side_back_s: float = 10.0
    min_s: float = 2.0  # shorter pieces are dropped
    score_lag_s: float = 7.0  # the score graphic updates about this long after the basket
    score_slack_s: float = 2.0  # ... give or take this


def shot_clock_resets(reads: pd.DataFrame, cfg: ClockPossessionConfig) -> pd.DataFrame:
    """reads: t, shot (NaN unreadable, -1 blank) -> t, value of every upward jump. The new
    value must be seen twice in a row (with the same or the next lower number)."""
    s = reads[reads["shot"] >= 0].reset_index(drop=True)
    v, t = s["shot"].to_numpy(float), s["t"].to_numpy(float)
    rows = []
    for i in range(1, len(v) - 1):
        confirmed = 0 <= v[i] - v[i + 1] <= 1
        if v[i] - v[i - 1] >= cfg.reset_jump and confirmed:
            rows.append((t[i], v[i]))
    return pd.DataFrame(rows, columns=["t", "value"])


def shot_clock_starts(reads: pd.DataFrame, cfg: ClockPossessionConfig) -> np.ndarray:
    """Times a new shot clock starts: a jump up to a full reset, or the clock leaving
    `reset_min` after standing there (a reset made while the ball was dead, or the clock held
    at 24 until the throw-in is touched)."""
    resets = shot_clock_resets(reads, cfg)
    full = resets.loc[resets["value"] >= cfg.reset_min, "t"].to_numpy(float)
    s = reads[reads["shot"] >= 0]
    v, t = s["shot"].to_numpy(float), s["t"].to_numpy(float)
    leave = (v[:-1] >= cfg.reset_min) & (v[1:] == cfg.reset_min - 1)
    return np.sort(np.concatenate([full, t[1:][leave]]))


def play_side(tracking: pd.DataFrame, cfg: ClockPossessionConfig) -> pd.DataFrame:
    """Per frame: t, side (+1 / -1 half where the players are, 0 around midcourt)."""
    g = tracking.groupby("frame").agg(t=("t", "first"), mx=("x", "median"))
    side = np.where(g["mx"] > cfg.side_x_m, 1, np.where(g["mx"] < -cfg.side_x_m, -1, 0))
    return g.assign(side=side).sort_values("t").reset_index()[["frame", "t", "side"]]


def _side_flips(side: pd.DataFrame, flip_s: float) -> list[float]:
    """Times where play moves to the other half and stays there at least `flip_s`."""
    s = side[side["side"] != 0]
    run = ((s["side"] != s["side"].shift()) | (s["t"].diff() > 3)).cumsum()
    g = s.groupby(run).agg(t0=("t", "first"), t1=("t", "last"), side=("side", "first"))
    g = g[g["t1"] - g["t0"] >= flip_s]
    ch = g["side"] != g["side"].shift()
    return g.loc[ch, "t0"].tolist()[1:]


def possessions_from_clock(
    reads: pd.DataFrame,
    tracking: pd.DataFrame,
    runs: pd.DataFrame,
    attacks: pd.DataFrame,
    cfg: ClockPossessionConfig,
) -> pd.DataFrame:
    """reads: t, shot; tracking: players (frame, t, x); runs: t0, t1, period (clock running);
    attacks: team_id, half, side (which basket a team attacks, `plays.spacing.attack_table`).
    -> possession_id, period, t0, t1, live_s, side, offense, defense, start_reason,
    n_resets (new 24 s for the same team), parts [(t0, t1), ...] (live stretches)."""
    side = play_side(tracking, cfg)
    ts, sv = side["t"].to_numpy(float), side["side"].to_numpy(int)
    resets = shot_clock_resets(reads, cfg)
    full = resets.loc[resets["value"] >= cfg.reset_min, "t"].to_numpy(float)
    flips = np.array(_side_flips(side, cfg.flip_s))
    starts = shot_clock_starts(reads, cfg)
    pieces = []
    for r in runs.itertuples():
        cuts = [(t, "reset") for t in full if r.t0 < t < r.t1]
        # a flip the shot clock explains comes a few seconds after the reset (crossing over)
        for f in flips:
            near = len(full) and np.min(np.abs(full - f)) <= 8.0
            if r.t0 < f < r.t1 and not near:
                cuts.append((f, "side"))
                # the old possession ended when the new shot clock started, a few seconds
                # before the players crossed; the backcourt time between belongs to nobody
                back = starts[(starts > max(f - cfg.side_back_s, r.t0)) & (starts < f)]
                if len(back):
                    cuts.append((float(back[-1]), "gap"))
        cuts = sorted(set(cuts))
        cuts = [(r.t0, "live"), *sorted(cuts), (r.t1, "")]
        for (a, why), (b, _) in zip(cuts[:-1], cuts[1:], strict=True):
            lo = a + cfg.cross_s if why == "reset" else a
            w = sv[(ts >= lo) & (ts <= b)]
            if not (w != 0).any():  # too short to leave the old half: judge by all of it
                w = sv[(ts >= a) & (ts <= b)]
            w = w[w != 0]
            sd = int(np.sign(w.sum())) if len(w) else 0
            agree = float((w == sd).mean()) if len(w) else 0.0
            if why != "gap":
                pieces.append(
                    dict(t0=a, t1=b, period=r.period, side=sd, why=why, side_agreement=agree)
                )
    team = {(int(a.half), int(a.side)): a.team_id for a in attacks.itertuples()}
    out: list[dict] = []
    for p in pieces:
        if p["side"] == 0 or p["t1"] - p["t0"] < cfg.min_s:
            continue
        half = 1 if p["period"] <= 2 else 2
        off = team[(half, p["side"])]
        last = out[-1] if out else None
        # resets while the bug or the clock was hidden between two live stretches don't show
        # up as pieces, so two stretches of the same team are one possession unless the shot
        # clock says a full possession of the other team fits in between: it can't, the game
        # clock was stopped
        if last and last["offense"] == off and last["period"] == p["period"]:
            last["t1"] = p["t1"]
            last["parts"].append((p["t0"], p["t1"]))
            last["n_resets"] += p["why"] == "reset"
            continue
        out.append(
            dict(
                period=int(p["period"]),
                t0=p["t0"],
                t1=p["t1"],
                side=p["side"],
                offense=off,
                defense=team[(half, -p["side"])],
                start_reason=p["why"],
                n_resets=0,
                parts=[(p["t0"], p["t1"])],
            )
        )
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df.insert(0, "possession_id", np.arange(len(df)))
    df["live_s"] = [sum(b - a for a, b in ps) for ps in df["parts"]]
    return df


def score_events(reads: pd.DataFrame, teams: dict[str, str]) -> pd.DataFrame:
    """reads: t + cleaned score columns; teams: score column -> team_id. -> t, team, points."""
    rows = []
    for col, team in teams.items():
        v = reads[col].to_numpy(float)
        for i in np.flatnonzero(np.diff(v) > 0) + 1:
            rows.append((float(reads["t"].iloc[i]), team, int(v[i] - v[i - 1])))
    return pd.DataFrame(rows, columns=["t", "team", "points"]).sort_values("t", ignore_index=True)


def attach_points(
    poss: pd.DataFrame, events: pd.DataFrame, cfg: ClockPossessionConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give every score change to the possession running `score_lag_s` before the graphic
    changed, or to a neighbour close in time if only that one belongs to the scoring team.
    -> (possessions + points, events + possession_id, `direct`: the possession found by time
    alone already was the scoring team's, an independent check of the attacking team)."""
    t0 = poss["t0"].to_numpy(float)
    pts = np.zeros(len(poss), int)
    rows = []
    for e in events.itertuples():
        k = max(int(np.searchsorted(t0, e.t - cfg.score_lag_s, "right")) - 1, 0)
        cand = [k] + [
            j
            for j in (k - 1, k + 1)
            if 0 <= j < len(poss)
            and poss["t0"].iloc[j] <= e.t
            and e.t <= poss["t1"].iloc[j] + cfg.score_lag_s + cfg.score_slack_s
        ]
        hit = next((j for j in cand if poss["offense"].iloc[j] == e.team), None)
        if hit is not None:
            pts[hit] += e.points
        rows.append(
            dict(
                t=e.t,
                team=e.team,
                points=e.points,
                possession_id=hit,
                direct=poss["offense"].iloc[k] == e.team,
            )
        )
    return poss.assign(points=pts), pd.DataFrame(rows)
