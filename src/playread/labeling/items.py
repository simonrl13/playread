"""Label queues and clip payloads (attack-normalized tracking as compact JSON).

Uses only TrackingFrame + Possession/screen tables, so it works for SportVU and CV games.
Predictions travel with each item for evaluation but are never sent to the page.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from playread.court.orientation import normalize_frame
from playread.court.spec import CourtSpec
from playread.data.schema import BALL

HZ = 25
POSSESSION_TYPES_SAMPLED = ("transition", "early_offense", "halfcourt", "backcourt")


@dataclass
class Item:
    key: str
    mode: str
    possession_id: int
    f0: int
    f1: int
    pred: dict  # hidden from the page
    t0: int | None = None  # PnR screen frame
    roles: dict[str, str] = field(default_factory=dict)  # entity_id -> BH/S/BHD/SD
    screen_xy: tuple[float, float] | None = None


def _round(a, nd=2):
    return [None if pd.isna(v) else round(float(v), nd) for v in a]


def possession_queue(poss: pd.DataFrame, screens: pd.DataFrame, n: int, seed: int) -> list[Item]:
    """Up to n possessions, stratified by predicted type (round-robin over shuffled types,
    so rare types are well represented; eval re-weights by `type_population`)."""
    rng = np.random.default_rng(seed)
    pools = {}
    for t in POSSESSION_TYPES_SAMPLED:
        ids = poss.loc[poss["possession_type"] == t, "possession_id"].to_list()
        pools[t] = [ids[i] for i in rng.permutation(len(ids))]
    population = {t: len(v) for t, v in pools.items()}
    picked: list[int] = []
    while len(picked) < n and any(pools.values()):
        for t in POSSESSION_TYPES_SAMPLED:
            if pools[t] and len(picked) < n:
                picked.append(int(pools[t].pop(0)))
    by_id = poss.set_index("possession_id", drop=False)
    items = []
    for pid in picked:
        r = by_id.loc[pid]
        term = r["terminal_frame"]
        f1 = int(min(r["end_frame"], term + 2 * HZ)) if pd.notna(term) else int(r["end_frame"])
        sc = screens[(screens["possession_id"] == pid) & screens["on_ball"].astype(bool)]
        pred = {
            "possession_type": r["possession_type"],
            "type_population": population[r["possession_type"]],
            "defense_set_time": _num(r.get("defense_set_time")),
            "gain_frame": _int(r.get("gain_frame")),
            "ball_screens": [int(f) for f in sc["frame"]],
        }
        items.append(
            Item(
                key=f"p{pid}",
                mode="possessions",
                possession_id=pid,
                f0=int(r["start_frame"]) - HZ // 2,
                f1=f1 + HZ // 2,
                pred=pred,
            )
        )
    return items


def pnr_queue(poss: pd.DataFrame, pnrs: pd.DataFrame, n: int, seed: int) -> list[Item]:
    rng = np.random.default_rng(seed)
    by_id = poss.set_index("possession_id", drop=False)
    order = rng.permutation(len(pnrs))[:n]
    items = []
    for i in order:
        p = pnrs.iloc[int(i)]
        pid, t0 = int(p["possession_id"]), int(p["frame"])
        r = by_id.loc[pid]
        roles = {
            p["screenee_id"]: "BH",
            p["screener_id"]: "S",
            p["screenee_def_id"]: "BHD",
            p["screener_def_id"]: "SD",
        }
        items.append(
            Item(
                key=f"p{pid}_f{t0}",
                mode="pnr",
                possession_id=pid,
                f0=max(int(r["start_frame"]), t0 - 3 * HZ),
                f1=t0 + int(3.5 * HZ),
                t0=t0,
                roles={k: v for k, v in roles.items() if isinstance(k, str)},
                screen_xy=(float(p["x"]), float(p["y"])),
                pred={
                    "possession_type": p["possession_type"],
                    "side": p["side"],
                    "dist_to_rim": round(float(p["dist_to_rim"]), 2),
                },
            )
        )
    return items


def _num(v):
    return None if v is None or pd.isna(v) else round(float(v), 2)


def _int(v):
    return None if v is None or pd.isna(v) else int(v)


def clip_payload(
    item: Item,
    tracking: pd.DataFrame,
    poss_row: pd.Series,
    spec: CourtSpec,
    teams: dict[str, str],
    names: dict[str, str],
) -> dict:
    """Everything the page needs to draw and scrub the clip; no predictions."""
    sl = tracking[(tracking["frame"] >= item.f0) & (tracking["frame"] <= item.f1)]
    if "period" in sl.columns:
        sl = sl[sl["period"] == poss_row["period"]]
    sl = normalize_frame(sl, int(poss_row["attack_side"]))
    frames = np.sort(sl["frame"].unique())
    per = sl.groupby("frame").first().reindex(frames)
    off, de = poss_row["offense_team_id"], poss_row["defense_team_id"]
    ents = []
    for eid, g in sl.groupby("entity_id", sort=True):
        g = g.set_index("frame").reindex(frames)
        team = g["team_id"].dropna().iloc[0]
        side = "ball" if eid == BALL else ("off" if team == off else "def" if team == de else "")
        if not side:
            continue
        j = g["jersey"].dropna()
        ent = {
            "id": str(eid),
            "side": side,
            "jersey": str(j.iloc[0]) if len(j) else "",
            "name": names.get(eid, ""),
            "role": item.roles.get(eid, ""),
            "x": _round(g["x"]),
            "y": _round(g["y"]),
        }
        if eid == BALL:
            ent["z"] = _round(g["z"])
        ents.append(ent)
    col = (lambda c: _round(per[c], 1)) if len(frames) else (lambda c: [])
    return {
        "key": item.key,
        "mode": item.mode,
        "possession_id": item.possession_id,
        "period": int(poss_row["period"]),
        "offense": teams.get(off, off),
        "defense": teams.get(de, de),
        "frames": [int(f) for f in frames],
        "game_clock": col("game_clock") if "game_clock" in per else [],
        "shot_clock": col("shot_clock") if "shot_clock" in per else [],
        "entities": ents,
        "t0": item.t0,
        "screen_xy": list(item.screen_xy) if item.screen_xy else None,
        "court": {**asdict(spec), "half_length": spec.half_length, "half_width": spec.half_width},
        "hz": HZ,
    }
