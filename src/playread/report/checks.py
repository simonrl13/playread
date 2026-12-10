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


def _since_gain(sl: pd.DataFrame, gain_frame) -> callable:
    gc = sl.groupby("frame")["game_clock"].first()
    if pd.isna(gain_frame) or int(gain_frame) not in gc.index:
        return lambda f: ""
    g0 = float(gc.loc[int(gain_frame)])

    def text(f: int) -> str:
        if f < int(gain_frame):
            return "before gaining possession"
        return f"{g0 - float(gc.get(f, np.nan)):.1f} s since gaining possession"

    return text


def _jersey(tracking_sl: pd.DataFrame, eid) -> str:
    j = tracking_sl.loc[tracking_sl["entity_id"] == eid, "jersey"]
    return f"#{j.iloc[0]}" if len(j) and isinstance(j.iloc[0], str) else str(eid)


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
    markers = []
    for s in screens.itertuples():
        kind = "ball screen" if s.on_ball else "off-ball screen"
        markers.append(Marker(s.x, s.y, kind, s.frame - HZ, s.frame + HZ))
    if pd.notna(term):
        b = sl[(sl["frame"] == int(term)) & (sl["entity_id"] == BALL)]
        if len(b):
            label = {"fga": "SHOT", "turnover": "TURNOVER", "ft": "FOUL/FT"}.get(
                poss["terminal_type"], "END"
            )
            markers.append(
                Marker(float(b["x"].iloc[0]), float(b["y"].iloc[0]), label, int(term), f1 + HZ)
            )
    if pd.notna(poss["gain_frame"]):
        b = sl[(sl["frame"] == int(poss["gain_frame"])) & (sl["entity_id"] == BALL)]
        if len(b):
            g = int(poss["gain_frame"])
            markers.append(Marker(float(b["x"].iloc[0]), float(b["y"].iloc[0]), "gain", g, g + HZ))
    off, de = poss["offense_team_id"], poss["defense_team_id"]
    tta = poss["time_to_action"]
    title = (
        f"possession {poss['possession_id']}  Q{poss['period']}  "
        f"{teams[off]['abbreviation']} ball  →  {str(poss['possession_type']).upper()}\n"
        f"gain→{poss['terminal_type']} {tta:.1f} s · {poss['defenders_back']} defenders back"
        f" · first screen {poss['first_screen_time']:.1f} s · start: {poss['start_reason']}"
    )
    return animate_frames(
        sl,
        spec,
        out,
        team_styles=_styles(teams, off, de),
        title=title,
        markers=markers,
        frame_text=_since_gain(sl, poss["gain_frame"]),
    )


def render_pnr(
    tracking: pd.DataFrame,
    pnr: pd.Series,
    poss: pd.Series,
    teams: dict,
    spec: CourtSpec,
    out: Path,
) -> Path:
    t0 = int(pnr["frame"])
    f0 = max(int(poss["start_frame"]), t0 - 3 * HZ)
    f1 = min(int(poss["end_frame"]), t0 + 3 * HZ)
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
    marker = Marker(float(pnr["x"]), float(pnr["y"]), "screen", t0 - HZ, t0 + HZ)
    return animate_frames(
        sl,
        spec,
        out,
        team_styles=_styles(teams, off, de),
        title=title,
        highlights=roles,
        markers=[marker],
        frame_text=lambda f: f"t0 {('+' if f >= t0 else '-')}{abs(f - t0) / HZ:.1f} s",
    )
