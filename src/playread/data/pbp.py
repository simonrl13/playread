"""NBA play-by-play (2015-16) -> Possession table aligned to SportVU frames.

Source: data/events/<game_id>.csv in github.com/sealneaward/nba-movement-data (MIT),
the stats.nba.com play-by-play for the SportVU games. Clock resolution is 1 s; we align
each event to tracking frames by game clock and refine shots/rebounds with the player's
distance to the ball.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from playread.court.spec import NBA, CourtSpec
from playread.data.possessions import validate_possessions
from playread.data.schema import BALL

# EVENTMSGTYPE codes
MADE_FG, MISSED_FG, FT, REBOUND, TURNOVER = 1, 2, 3, 4, 5
PERIOD_START, PERIOD_END = 12, 13
ACTIONS = {MADE_FG, MISSED_FG, FT, REBOUND, TURNOVER}
# EVENTMSGACTIONTYPE for free throws
FT_LAST = {10, 12, 15}  # 1 of 1, 2 of 2, 3 of 3 -> a made one ends the possession
FT_IGNORE = {16, 21, 22}  # technical FTs: shot by whoever, possession unaffected


def _clock_seconds(s: str) -> float:
    m, sec = str(s).split(":")
    return int(m) * 60 + float(sec)


def load_pbp(path) -> pd.DataFrame:
    """Read a play-by-play CSV into a tidy event table."""
    raw = pd.read_csv(path, dtype={"GAME_ID": str})
    desc = (
        raw["HOMEDESCRIPTION"]
        .astype(object)
        .fillna(raw["VISITORDESCRIPTION"].astype(object))
        .fillna(raw["NEUTRALDESCRIPTION"].astype(object))
        .fillna("")
        .astype(str)
    )
    team = raw["PLAYER1_TEAM_ID"]
    is_team_event = team.isna() & raw["PERSON1TYPE"].isin([2, 3])
    team_id = np.where(
        team.notna(),
        team.fillna(0).astype("int64").astype(str),
        np.where(is_team_event, raw["PLAYER1_ID"].astype("int64").astype(str), ""),
    )
    player_id = np.where(
        team.notna() & (raw["PLAYER1_ID"] != 0), raw["PLAYER1_ID"].astype("int64").astype(str), ""
    )
    msg = raw["EVENTMSGTYPE"].astype(int)
    made = np.where(msg == FT, ~desc.str.startswith("MISS"), msg == MADE_FG)
    return pd.DataFrame(
        {
            "game_id": raw["GAME_ID"].str.zfill(10),
            "event_num": raw["EVENTNUM"].astype(int),
            "period": raw["PERIOD"].astype(int),
            "clock": raw["PCTIMESTRING"].map(_clock_seconds),
            "msg_type": msg,
            "action_type": raw["EVENTMSGACTIONTYPE"].astype(int),
            "team_id": pd.Series(team_id).replace("", None),
            "player_id": pd.Series(player_id).replace("", None),
            "made": made.astype(bool),
            "desc": desc,
        }
    )


@dataclass
class _Poss:
    team: str
    period: int
    start_event: dict | None
    start_reason: str
    actions: list[dict] = field(default_factory=list)
    terminal: dict | None = None
    ended: bool = False
    end_reason: str | None = None
    end_event: dict | None = None

    def add(self, ev: dict) -> None:
        self.actions.append(ev)
        m = ev["msg_type"]
        if self.terminal is None and m in (MADE_FG, MISSED_FG, FT, TURNOVER):
            self.terminal = ev
        if m == MADE_FG:
            self.ended, self.end_reason, self.end_event = True, "made_fg", ev
        elif m == TURNOVER:
            self.ended, self.end_reason, self.end_event = True, "turnover", ev
        elif m == FT and ev["made"] and ev["action_type"] in FT_LAST:
            self.ended, self.end_reason, self.end_event = True, "made_ft", ev


def _is_and_one(cur: _Poss, ev: dict) -> bool:
    last = cur.end_event
    return (
        cur.end_reason == "made_fg"
        and ev["msg_type"] == FT
        and ev["team_id"] == cur.team
        and last is not None
        and ev["clock"] == last["clock"]
    )


def _unfinished_reason(cur: _Poss) -> str:
    last_shot = next(
        (a for a in reversed(cur.actions) if a["msg_type"] in (MISSED_FG, FT, MADE_FG)), None
    )
    if last_shot is None:
        return "other"
    return "missed_ft" if last_shot["msg_type"] == FT else "missed_fg"


def possessions_from_pbp(events: pd.DataFrame) -> list[_Poss]:
    """Split play-by-play into possessions (no tracking needed)."""
    out: list[_Poss] = []
    # stats.nba.com event numbers are not always chronological: order by game clock,
    # breaking ties (same second) by event number.
    ordered = events.assign(_neg_clock=-events["clock"]).sort_values(
        ["period", "_neg_clock", "event_num"], kind="stable"
    )
    for period, pev in ordered.drop(columns="_neg_clock").groupby("period"):
        rows = pev.to_dict("records")
        start = next((r for r in rows if r["msg_type"] == PERIOD_START), None)
        end = next((r for r in rows if r["msg_type"] == PERIOD_END), None)
        cur: _Poss | None = None
        for ev in rows:
            if ev["msg_type"] not in ACTIONS or ev["team_id"] is None:
                continue
            if ev["msg_type"] == FT and ev["action_type"] in FT_IGNORE:
                continue
            if cur is not None:
                if ev["team_id"] == cur.team and not cur.ended:
                    cur.add(ev)  # incl. offensive rebounds
                    continue
                if _is_and_one(cur, ev):
                    cur.ended, cur.end_reason, cur.end_event = False, None, None
                    cur.add(ev)
                    continue
                if not cur.ended:  # ball changed hands without a made shot / turnover
                    cur.end_reason = _unfinished_reason(cur)
                    cur.end_event = ev if ev["msg_type"] == REBOUND else cur.actions[-1]
                out.append(cur)
            if ev["msg_type"] == REBOUND:
                s_ev, reason = ev, "def_rebound" if cur is not None else "other"
            elif cur is None:
                s_ev, reason = start, "period_start"
            else:
                s_ev = cur.end_event
                reason = cur.end_reason if cur.end_reason in ("made_fg", "made_ft") else None
                reason = reason or ("turnover" if cur.end_reason == "turnover" else "other")
            cur = _Poss(ev["team_id"], int(period), start_event=s_ev, start_reason=reason)
            cur.add(ev)
        if cur is not None:
            if not cur.ended:
                cur.end_reason, cur.end_event = "period_end", end
            out.append(cur)
    return out


# --- alignment to tracking -------------------------------------------------------------


class _FrameIndex:
    """Game-clock -> frame lookups and player/ball positions for refinement."""

    def __init__(self, tracking: pd.DataFrame, spec: CourtSpec = NBA):
        fc = tracking.groupby("frame", sort=True).agg(
            period=("period", "first"), gc=("game_clock", "first")
        )
        self.by_period = {p: g for p, g in fc.groupby("period")}
        ball = tracking[tracking["entity_id"] == BALL]
        self.ball = ball.set_index("frame")[["x", "y", "z"]]
        rx = spec.half_length - spec.rim_from_baseline
        b = self.ball
        d_rim = np.minimum(np.hypot(b["x"] - rx, b["y"]), np.hypot(b["x"] + rx, b["y"]))
        self.ball_at_rim = (d_rim < 1.0) & (b["z"] > 2.5)
        pl = tracking[tracking["entity_id"] != BALL]
        self.players = pl.set_index(["entity_id", "frame"])[["x", "y"]].sort_index()

    def at_clock(self, period: int, clock: float) -> float:
        g = self.by_period.get(period)
        if g is None:
            return np.nan
        hit = g.index[g["gc"] < clock + 1.0]
        return float(hit[0]) if len(hit) else np.nan

    def window(self, period: int, clock: float, before: float = 1.5, after: float = 0.5):
        g = self.by_period.get(period)
        if g is None:
            return np.array([], dtype=np.int64)
        m = (g["gc"] <= clock + before) & (g["gc"] > clock - after)
        return g.index[m].to_numpy()

    def ball_dist(self, player_id: str, frames: np.ndarray) -> np.ndarray:
        if player_id not in self.players.index.get_level_values(0):
            return np.full(len(frames), np.inf)
        p = self.players.loc[player_id].reindex(frames)
        b = self.ball.reindex(frames)
        d = np.hypot(p["x"].to_numpy() - b["x"].to_numpy(), p["y"].to_numpy() - b["y"].to_numpy())
        return np.where(np.isnan(d), np.inf, d)

    def period_bounds(self, period: int) -> tuple[float, float]:
        g = self.by_period.get(period)
        return (float(g.index[0]), float(g.index[-1])) if g is not None else (np.nan, np.nan)


def shot_release(ix: _FrameIndex, ev: dict, *, touch_dist: float = 1.2) -> float:
    """Release frame of a field-goal attempt, searched around the play-by-play clock (which
    lags the release): for the latest ball arrival at a rim that the shooter touched the
    ball before (since the previous arrival), the shooter's last touch before it.
    Handles tips/putbacks, where an earlier miss reached the rim first."""
    w = ix.window(ev["period"], ev["clock"], before=6.0, after=2.0)
    pid = ev.get("player_id")
    if not len(w) or not pid:
        return np.nan
    touch = ix.ball_dist(pid, w) < touch_dist
    if not touch.any():
        return np.nan
    at_rim = ix.ball_at_rim.reindex(w, fill_value=False).to_numpy()
    onsets = np.flatnonzero(at_rim & ~np.r_[False, at_rim[:-1]])
    for k in range(len(onsets) - 1, -1, -1):
        lo = onsets[k - 1] if k > 0 else -1
        hits = np.flatnonzero(touch[lo + 1 : onsets[k]])
        if len(hits):
            return float(w[lo + 1 + hits[-1]])
    return float(w[np.flatnonzero(touch)[-1]])  # blocked / airball: last touch in window


def event_frame(
    ix: _FrameIndex, ev: dict | None, *, touch_dist: float = 1.2, after: float = np.nan
) -> float:
    """Frame of a play-by-play event. Shots: release (see shot_release); rebounds: first
    frame the rebounder touches the ball after frame `after` (the missed shot); else the
    first frame at the event's clock."""
    if ev is None:
        return np.nan
    base = ix.at_clock(ev["period"], ev["clock"])
    pid = ev.get("player_id")
    if ev["msg_type"] in (MADE_FG, MISSED_FG) and pid:
        rel = shot_release(ix, ev, touch_dist=touch_dist)
        return base if np.isnan(rel) else rel
    if ev["msg_type"] == REBOUND and pid:
        # The play-by-play clock can lag the real rebound by 6+ s (tip scrambles), so
        # search from the missed shot's release on, not from the rebound's clock.
        before = 12.0 if not np.isnan(after) else 1.5
        w = ix.window(ev["period"], ev["clock"], before=before, after=1.5)
        if not np.isnan(after):
            w = w[w > after]
        touch = w[ix.ball_dist(pid, w) < touch_dist]
        if len(touch):
            return float(touch[0])
        if not np.isnan(after):
            return max(base, after) if not np.isnan(base) else after
    return base


def _last_shot(p: _Poss) -> dict | None:
    return next((a for a in reversed(p.actions) if a["msg_type"] in (MADE_FG, MISSED_FG, FT)), None)


def possession_table(
    events: pd.DataFrame, tracking: pd.DataFrame, spec: CourtSpec = NBA
) -> pd.DataFrame:
    """Possessions from play-by-play, with start/terminal/end frames from SportVU tracking."""
    poss = possessions_from_pbp(events)
    teams = sorted({p.team for p in poss})
    if len(teams) != 2:
        raise ValueError(f"expected 2 teams in play-by-play, got {teams}")
    ix = _FrameIndex(tracking, spec)
    rows = []
    rebound_frames: dict[int, float] = {}  # event_num -> frame, shared by end/start
    for i, p in enumerate(poss):
        first, last = ix.period_bounds(p.period)
        if p.start_reason == "period_start":
            start = first
        elif p.start_event is not None and p.start_event["event_num"] in rebound_frames:
            start = rebound_frames[p.start_event["event_num"]]
        else:
            start = event_frame(ix, p.start_event)
        if p.end_reason == "period_end":
            end = last
        elif p.end_event is not None and p.end_event["msg_type"] == REBOUND:
            shot = _last_shot(p)
            end = event_frame(ix, p.end_event, after=event_frame(ix, shot) if shot else np.nan)
            rebound_frames[p.end_event["event_num"]] = end
        else:
            end = event_frame(ix, p.end_event)
        term = p.terminal
        rows.append(
            {
                "game_id": str(events["game_id"].iloc[0]),
                "possession_id": i,
                "period": p.period,
                "offense_team_id": p.team,
                "defense_team_id": next(t for t in teams if t != p.team),
                "start_reason": p.start_reason,
                "end_reason": p.end_reason,
                "terminal_type": {MADE_FG: "fga", MISSED_FG: "fga", FT: "ft", TURNOVER: "turnover"}[
                    term["msg_type"]
                ]
                if term
                else "none",
                "terminal_player_id": term.get("player_id") if term else None,
                "start_frame": start,
                "terminal_frame": event_frame(ix, term) if term else np.nan,
                "end_frame": end,
                "start_event_num": p.start_event["event_num"] if p.start_event else pd.NA,
                "terminal_event_num": term["event_num"] if term else pd.NA,
                "end_event_num": p.end_event["event_num"] if p.end_event else pd.NA,
            }
        )
    df = pd.DataFrame(rows)
    for c in ("start_frame", "terminal_frame", "end_frame"):
        df[c] = df[c].astype("Int64")
    for c in ("start_event_num", "terminal_event_num", "end_event_num"):
        df[c] = df[c].astype("Int64")
    # Events in the same clock second can come out in the wrong order after refinement
    # (e.g. shot release vs. steal). Clamp to start <= terminal <= end and flag the row.
    s, t, e = df["start_frame"], df["terminal_frame"], df["end_frame"]
    clamped = (s.notna() & e.notna() & (e < s)).fillna(False)
    df.loc[clamped, "end_frame"] = s[clamped]
    e = df["end_frame"]
    t_low = (t.notna() & s.notna() & (t < s)).fillna(False)
    t_high = (t.notna() & e.notna() & (t > e)).fillna(False)
    df.loc[t_low, "terminal_frame"] = s[t_low]
    df.loc[t_high, "terminal_frame"] = e[t_high]
    df["frames_clamped"] = clamped | t_low | t_high
    return validate_possessions(df)
