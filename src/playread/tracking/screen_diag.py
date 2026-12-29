"""How well are the attackers tracked around screen moments? (diagnosis for milestone 3)

For one moment t of one possession and one attacker slot ("team_light:C"), over [t - half,
t + half] at the video sample rate:

- seen: the slot has its own detection (lineups);
- guessed: no detection, the position is a repair fill (straight line, `repaired.guess`);
- open: no position at all;
- fragments / jumps: how many track fragments the slot is made of in the window, and how
  often its seen position moves faster than `jump_speed` between two samples (an id that
  jumped to another person);
- cause of every sample without a detection, from all raw detections of the frame:
  `unassigned` (a player box of no slot lies within `near_m` of where the slot should be),
  `referee` (only a box classed as referee is there), `merged` (only another slot's box is
  there: two people in one box, typically attacker and defender at the screen),
  `out_of_view` (no box, and where the slot should be lies outside the broadcast picture),
  `none` (no box although in the picture: hidden behind another
  player or missed by the detector), `unknown`
  (no idea where the slot is).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CAUSES = ("unassigned", "referee", "merged", "out_of_view", "none", "unknown")


@dataclass(frozen=True)
class DiagConfig:
    half_s: float = 1.0
    near_m: float = 1.0
    image_w: float = 1280.0
    image_h: float = 720.0
    jump_speed: float = 20.0  # m/s between two seen samples (2 m in 0.1 s): no player
    # runs that fast; feet jitter alone makes 5% of 0.1 s steps longer than 0.8 m


def _expected(rep: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    """Where the slot should be at times t: its repaired positions, else a straight line
    between the nearest known positions (for the cause check only)."""
    out = np.full((len(t), 2), np.nan)
    if rep.empty:
        return out
    rt = rep["t"].to_numpy(float)
    for k in (0, 1):
        v = rep[["x", "y"][k]].to_numpy(float)
        inside = (t >= rt.min()) & (t <= rt.max())
        out[inside, k] = np.interp(t[inside], rt, v)
    return out


def slot_window(
    slot: str,
    t: float,
    times: np.ndarray,
    frames: np.ndarray,
    lineups: pd.DataFrame,
    repaired: pd.DataFrame,
    dets: pd.DataFrame,
    cfg: DiagConfig,
    court_to_image: dict | None = None,
) -> dict:
    """lineups / repaired: rows of one possession; dets: raw detections (frame, cls, x, y)
    of the same frames, players and referees; times / frames: the possession's samples."""
    w = np.abs(times - t) <= cfg.half_s
    ft, ff = times[w], frames[w]
    n = len(ff)
    own = lineups[(lineups["player"] == slot) & lineups["frame"].isin(ff)]
    rep = repaired[repaired["player"] == slot]
    seen = np.isin(ff, own["frame"].to_numpy())
    rep_w = rep[rep["frame"].isin(ff)]
    guessed = np.isin(ff, rep_w.loc[rep_w["guess"], "frame"].to_numpy()) & ~seen
    has_pos = np.isin(ff, rep_w["frame"].to_numpy()) | seen
    o = own.sort_values("frame")
    ot, oxy = o["t"].to_numpy(float), o[["x", "y"]].to_numpy(float)
    if len(ot) > 1:
        v = np.hypot(*np.diff(oxy, axis=0).T) / np.maximum(np.diff(ot), 1e-6)
        jumps = int((v > cfg.jump_speed).sum())
    else:
        jumps = 0
    causes = dict.fromkeys(CAUSES, 0)
    exp = _expected(rep.sort_values("t"), ft)
    assigned = lineups[lineups["frame"].isin(ff)]
    for k in np.flatnonzero(~seen):
        if np.isnan(exp[k]).any():
            causes["unknown"] += 1
            continue
        f = ff[k]
        ex, ey = exp[k]

        def near(d, ex=ex, ey=ey):
            return np.hypot(d["x"] - ex, d["y"] - ey) <= cfg.near_m

        df_ = dets[dets["frame"] == f]
        a = assigned[assigned["frame"] == f]
        here = df_[near(df_)]
        boxes = here[here["cls"] == "player"]
        mine = a[near(a)]
        # a raw box near the slot that no slot took (match boxes by their court position)
        taken = {(round(x, 3), round(y, 3)) for x, y in a[["x", "y"]].to_numpy()}
        free = [
            1 for x, y in boxes[["x", "y"]].to_numpy() if (round(x, 3), round(y, 3)) not in taken
        ]
        H = (court_to_image or {}).get(f)
        if H is not None:
            u, v, z = H @ np.array([exp[k, 0], exp[k, 1], 1.0])
            inside = z > 0 and 0 <= u / z <= cfg.image_w and 0 <= v / z <= cfg.image_h
        else:
            inside = True
        if free:
            causes["unassigned"] += 1
        elif (here["cls"] == "referee").any() and not len(mine):
            causes["referee"] += 1
        elif len(mine):
            causes["merged"] += 1
        elif not inside:
            causes["out_of_view"] += 1
        else:
            causes["none"] += 1
    return {
        "slot": slot,
        "samples": n,
        "seen": float(seen.mean()) if n else np.nan,
        "guessed": float(guessed.mean()) if n else np.nan,
        "open": float((~has_pos).mean()) if n else np.nan,
        "fragments": int(o["entity_id"].nunique()),
        "jumps": jumps,
        **{f"cause_{c}": v for c, v in causes.items()},
    }


def moment_rows(
    moments: pd.DataFrame,
    lineups: pd.DataFrame,
    repaired: pd.DataFrame,
    dets: pd.DataFrame,
    cfg: DiagConfig,
    court_to_image: dict | None = None,
) -> pd.DataFrame:
    """moments: possession_id, t, kind, offense, and optional slots (list of slot names, e.g.
    the screener and the screen's user); default: all attacker slots of the possession.
    -> one row per moment and slot."""
    out = []
    for pid, mm in moments.groupby("possession_id"):
        lu = lineups[lineups["possession_id"] == pid]
        rp = repaired[repaired["possession_id"] == pid]
        smp = rp.drop_duplicates("frame").sort_values("frame")
        times, frames = smp["t"].to_numpy(float), smp["frame"].to_numpy()
        d = dets[dets["frame"].isin(frames)]
        for m in mm.itertuples():
            team = m.offense
            slots = getattr(m, "slots", None)
            if not isinstance(slots, list | tuple) or not len(slots):
                slots = sorted(s for s in rp["player"].unique() if s.startswith(team + ":"))
                if len(slots) < 5:  # a slot the lineup never filled counts as open throughout
                    slots += [f"{team}:missing{i}" for i in range(5 - len(slots))]
            for s in slots:
                r = slot_window(s, m.t, times, frames, lu, rp, d, cfg, court_to_image)
                out.append({"possession_id": pid, "t": m.t, "kind": m.kind, **r})
    return pd.DataFrame(out)


def summarize(rows: pd.DataFrame) -> dict:
    """Per kind of moment: share of slot-windows fully seen, share of samples seen / guessed /
    open, windows with a fragment change or a jump, and the causes of missing samples."""
    res = {}
    for kind, g in rows.groupby("kind"):
        miss = g[[f"cause_{c}" for c in CAUSES]].sum()
        res[kind] = {
            "moments": int(g[["possession_id", "t"]].drop_duplicates().shape[0]),
            "slot_windows": len(g),
            "fully_seen": float((g["seen"] >= 0.999).mean()),
            "mostly_seen": float((g["seen"] >= 0.8).mean()),
            "seen": float(g["seen"].mean()),
            "guessed": float(g["guessed"].mean()),
            "open": float(g["open"].mean()),
            "fragment_change": float((g["fragments"] > 1).mean()),
            "jump": float((g["jumps"] > 0).mean()),
            "missing_samples": int(miss.sum()),
            **{f"cause_{c}": float(miss[f"cause_{c}"] / max(miss.sum(), 1)) for c in CAUSES},
        }
    return res
