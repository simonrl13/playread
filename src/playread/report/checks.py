"""Animations for checking possession types and detected PnRs by eye (attack-normalized:
the offense always attacks the basket on the right)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from playread.court.orientation import normalize_frame
from playread.court.spec import CourtSpec
from playread.data.schema import BALL
from playread.report.animate import Marker, TeamStyle, animate_frames

HZ = 25
OFFENSE_COLOR, DEFENSE_COLOR = "#1f4e9c", "#c0392b"


def _slice(
    tracking: pd.DataFrame, f0: int, f1: int, attack_side: int, period: int | None = None
) -> pd.DataFrame:
    sl = tracking[(tracking["frame"] >= f0) & (tracking["frame"] <= f1)]
    if period is not None and "period" in sl.columns:
        sl = sl[sl["period"] == period]  # padding must not spill into the next period
    return normalize_frame(sl, attack_side)


def _styles(teams: dict, offense: str, defense: str) -> dict[str, TeamStyle]:
    return {
        offense: TeamStyle(f"{teams[offense]['abbreviation']} (offense)", OFFENSE_COLOR),
        defense: TeamStyle(f"{teams[defense]['abbreviation']} (defense)", DEFENSE_COLOR),
    }


def _clock(sl: pd.DataFrame) -> pd.Series:
    return sl.groupby("frame")["game_clock"].first()


def _frame_at(gc: pd.Series, f0: int, seconds: float) -> int | None:
    """First frame >= f0 at which `seconds` of game clock have run since frame f0."""
    if pd.isna(seconds) or f0 not in gc.index:
        return None
    hit = gc.index[(gc.index >= f0) & (gc.loc[f0] - gc >= seconds - 1e-6)]
    return int(hit[0]) if len(hit) else None


def _since_gain(sl: pd.DataFrame, gain_frame, set_frame: int | None) -> callable:
    gc = _clock(sl)
    if pd.isna(gain_frame) or int(gain_frame) not in gc.index:
        return lambda f: ""
    g0 = float(gc.loc[int(gain_frame)])

    def text(f: int) -> str:
        if f < int(gain_frame):
            return "before gaining possession"
        out = f"{g0 - float(gc.get(f, np.nan)):.1f} s since gaining possession"
        if set_frame is not None:
            out += " · DEFENSE SET" if f >= set_frame else " · defense not set"
        return out

    return text


def _jersey(tracking_sl: pd.DataFrame, eid) -> str:
    j = tracking_sl.loc[tracking_sl["entity_id"] == eid, "jersey"]
    return f"#{j.iloc[0]}" if len(j) and isinstance(j.iloc[0], str) else str(eid)


def _ball_marker(sl, frame, label, f_end) -> Marker | None:
    b = sl[(sl["frame"] == int(frame)) & (sl["entity_id"] == BALL)]
    if not len(b):
        return None
    return Marker(float(b["x"].iloc[0]), float(b["y"].iloc[0]), label, int(frame), int(f_end))


def _fmt(v, unit=" s") -> str:
    return "—" if pd.isna(v) else f"{v:.1f}{unit}"


def render_possession(
    tracking: pd.DataFrame,
    poss: pd.Series,
    screens: pd.DataFrame,
    teams: dict,
    spec: CourtSpec,
    out: Path,
) -> Path:
    term = poss["terminal_frame"]
    f0 = int(poss["start_frame"]) - HZ // 2
    f1 = int(min(poss["end_frame"], term + 2 * HZ)) if pd.notna(term) else int(poss["end_frame"])
    sl = _slice(tracking, f0, f1 + HZ // 2, int(poss["attack_side"]), int(poss["period"]))
    gc = _clock(sl)
    gain = poss["gain_frame"]
    g = int(gain) if pd.notna(gain) else None
    set_frame = _frame_at(gc, g, poss["defense_set_time"]) if g is not None else None
    cross = _frame_at(gc, g, poss["crossing_time"]) if g is not None else None
    markers = []
    for sc in screens.itertuples():
        kind = "BALL SCREEN" if sc.on_ball else "off-ball screen"
        markers.append(Marker(sc.x, sc.y, kind, sc.frame - HZ, sc.frame + HZ))
    if pd.notna(term):
        label = {"fga": "SHOT", "turnover": "TURNOVER", "ft": "FOUL/FT"}.get(
            poss["terminal_type"], "END"
        )
        markers.append(_ball_marker(sl, term, label, f1 + HZ))
    if g is not None:
        markers.append(_ball_marker(sl, g, "gain", g + HZ))
    if cross is not None and cross != g and pd.notna(poss["defenders_back"]):
        lab = f"crosses: {int(poss['defenders_back'])} D back / {int(poss['attackers_ahead'])} O"
        markers.append(_ball_marker(sl, cross, lab, cross + 2 * HZ))
    off, de = poss["offense_team_id"], poss["defense_team_id"]
    ptype = str(poss["possession_type"]).upper()
    if poss.get("transition_reason"):
        ptype += f" ({poss['transition_reason']})"
    title = (
        f"possession {poss['possession_id']}  Q{poss['period']}  "
        f"{teams[off]['abbreviation']} ball  →  {ptype}\n"
        f"gain→{poss['terminal_type']} {_fmt(poss['time_to_action'])} · defense set "
        f"{_fmt(poss['defense_set_time'])} · first ball screen "
        f"{_fmt(poss['first_screen_time'])} · start: {poss['start_reason']}"
    )
    return animate_frames(
        sl,
        spec,
        out,
        team_styles=_styles(teams, off, de),
        title=title,
        markers=[m for m in markers if m is not None],
        frame_text=_since_gain(sl, gain, set_frame),
    )


def render_pnr(
    tracking: pd.DataFrame,
    pnr: pd.Series,
    poss: pd.Series,
    teams: dict,
    spec: CourtSpec,
    out: Path,
    *,
    after_s: float = 3.5,
    trail_s: float = 1.0,
) -> Path:
    t0 = int(pnr["frame"])
    f0 = max(int(poss["start_frame"]), t0 - 3 * HZ)
    f1 = t0 + int(after_s * HZ)  # past the possession end if needed, to see the outcome
    sl = _slice(tracking, f0, f1, int(poss["attack_side"]), int(poss["period"]))
    roles = {
        pnr["screenee_id"]: "BH",
        pnr["screener_id"]: "S",
        pnr["screenee_def_id"]: "BHD",
        pnr["screener_def_id"]: "SD",
    }
    roles = {k: v for k, v in roles.items() if isinstance(k, str)}
    who = ", ".join(f"{v} {_jersey(sl, k)}" for k, v in roles.items())
    off, de = poss["offense_team_id"], poss["defense_team_id"]
    title = (
        f"PnR  possession {poss['possession_id']} ({pnr['possession_type']})  "
        f"Q{poss['period']}  {teams[off]['abbreviation']} ball\n"
        f"{who} · screen {pnr['elapsed']:.1f} s after gain · {pnr['side']}, "
        f"{pnr['dist_to_rim']:.1f} m from rim"
    )
    markers = [Marker(float(pnr["x"]), float(pnr["y"]), "screen", t0 - HZ, t0 + HZ)]
    term = poss["terminal_frame"]
    if pd.notna(term) and f0 <= term <= f1:
        label = {"fga": "SHOT", "turnover": "TURNOVER", "ft": "FOUL/FT"}.get(
            poss["terminal_type"], "END"
        )
        markers.append(_ball_marker(sl, term, label, f1))
    if int(poss["end_frame"]) < f1:
        markers.append(_ball_marker(sl, int(poss["end_frame"]), "possession ends", f1))
    return animate_frames(
        sl,
        spec,
        out,
        team_styles=_styles(teams, off, de),
        title=title,
        highlights=roles,
        markers=[m for m in markers if m is not None],
        frame_text=lambda f: f"t0 {('+' if f >= t0 else '-')}{abs(f - t0) / HZ:.1f} s",
        player_trails=dict.fromkeys(roles, int(trail_s * HZ)),
    )
