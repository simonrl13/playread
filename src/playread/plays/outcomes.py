"""PnR outcome v1 (small on purpose): what ended the possession after the screen.

Uses the possession's terminal action (shot / foul / turnover from the play-by-play or a CV
event detector) and who took it:
  bh_shot          shot (or shooting foul) by the ball handler
  roll_pop_finish  ... by the screener
  pass_shot        ... by a teammate (zone from the shooter's position)
  turnover
  reset            no terminal action within window_s of the screen
  unknown          PnR after the possession's first action (second chance) or no data
`switch_mismatch` is a label category but is not predicted here (needs coverage + matchup).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from playread.court.orientation import normalize_xy
from playread.court.spec import CourtSpec
from playread.plays.view import HZ

OUTCOMES = ("bh_shot", "pass_shot", "roll_pop_finish", "turnover", "reset", "unknown")
ZONES = ("rim", "paint", "midrange", "corner3", "above_break3")


@dataclass(frozen=True)
class OutcomeConfig:
    window_s: float = 6.0  # terminal action within this many s of t0 counts as the outcome
    rim_radius: float = 1.5  # m from the rim center = "rim" zone


def shot_zone(x: float, y: float, spec: CourtSpec, rim_radius: float = 1.5) -> str:
    """Zone of a shot from (x, y) in attack-normalized coordinates (rim at +x)."""
    rx, _ = spec.rim(1)
    d = float(np.hypot(x - rx, y))
    corner = abs(y) >= spec.three_pt_corner and x >= spec.half_length - spec.three_pt_corner_depth
    if corner:
        return "corner3"
    if d >= spec.three_pt_radius:
        return "above_break3"
    if d <= rim_radius:
        return "rim"
    if x >= spec.half_length - spec.key_length and abs(y) <= spec.key_width / 2:
        return "paint"
    return "midrange"


def pnr_outcomes(
    pnrs: pd.DataFrame,
    possessions: pd.DataFrame,
    tracking: pd.DataFrame,
    spec: CourtSpec,
    cfg: OutcomeConfig,
) -> pd.DataFrame:
    """pnrs + outcome, outcome_zone, outcome_player_id, outcome_after_s."""
    by_id = possessions.set_index("possession_id")
    pos = tracking.set_index(["frame", "entity_id"])[["x", "y"]]
    rows = []
    for p in pnrs.itertuples(index=False):
        r = by_id.loc[p.possession_id]
        term, kind = r["terminal_frame"], r["terminal_type"]
        out = {"outcome": "unknown", "outcome_zone": None, "outcome_player_id": None}
        out["outcome_after_s"] = np.nan
        if pd.isna(term) or kind == "none":
            rows.append(out)
            continue
        dt = (int(term) - int(p.frame)) / HZ  # wall time; possessions rarely span stoppages
        out["outcome_after_s"] = dt
        if dt < 0:
            pass  # PnR in a second chance: the first action was before it
        elif dt > cfg.window_s:
            out["outcome"] = "reset"
        elif kind == "turnover":
            out["outcome"] = "turnover"
            out["outcome_player_id"] = r["terminal_player_id"]
        else:  # fga / ft (shooting foul)
            shooter = r["terminal_player_id"]
            out["outcome_player_id"] = shooter
            if shooter == p.screenee_id:
                out["outcome"] = "bh_shot"
            elif shooter == p.screener_id:
                out["outcome"] = "roll_pop_finish"
            else:
                out["outcome"] = "pass_shot"
            if (int(term), shooter) in pos.index:
                x, y = pos.loc[(int(term), shooter)]
                x, y = normalize_xy(x, y, int(r["attack_side"]))
                out["outcome_zone"] = shot_zone(float(x), float(y), spec, cfg.rim_radius)
        rows.append(out)
    extra = pd.DataFrame(rows, index=pnrs.index)
    return pd.concat([pnrs, extra], axis=1)
