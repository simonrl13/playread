"""Give a player's gaps the boxes nobody took (after tracking/lineup, before tracking/repair).

At screens the attackers are often not seen although a player box is right where they should
be: a detection the tracker never kept, a fragment the lineup step left out, or one with the
wrong team vote (g1 diagnosis, docs/RESULTS.md 2026-12-29). Here, per live stretch, every
slot ("team_light:C") without its own box in a frame predicts where it should be: between
two of its sightings at most `max_gap_s` apart (straight line), or up to `max_extend_s` past
its first / last sighting (standing still). Leftover player boxes of the frame within
`base_radius_m + speed_m_s * dt` of the prediction (dt: time to the nearest sighting, the
radius capped at `max_radius_m`) are matched to the slots of the frame one to one, nearest
first. A box is ambiguous, and nobody gets it, when a second slot claims it within
`ambiguity_m` of the winner's distance. Predictions use only the lineup's own sightings (one
pass), so a recovered box never leads to the next one: no chain that could drift onto
somebody else.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BOX = ["x0", "y0", "x1", "y1"]


def _boxkey(df: pd.DataFrame) -> pd.DataFrame:
    """Boxes as float64 rounded to 0.01 px, so a detection compares equal across tables
    (the detection cache stores float32)."""
    return df.assign(**{c: df[c].astype(float).round(2) for c in BOX})


@dataclass(frozen=True)
class RecoverConfig:
    enabled: bool = True
    max_gap_s: float = 2.0  # predict inside gaps up to this long (as tracking/repair fills)
    max_extend_s: float = 1.0  # ... and this far past a path's first / last sighting
    base_radius_m: float = 0.75
    speed_m_s: float = 3.0
    max_radius_m: float = 2.0
    ambiguity_m: float = 0.3


def _predict(ts: np.ndarray, xy: np.ndarray, t: float, cfg: RecoverConfig):
    """-> (predicted xy, seconds to the nearest sighting) or None."""
    k = np.searchsorted(ts, t)
    before = k - 1 if k > 0 else None
    after = k if k < len(ts) else None
    if before is not None and after is not None and ts[after] - ts[before] <= cfg.max_gap_s:
        w = (t - ts[before]) / (ts[after] - ts[before])
        return xy[before] + w * (xy[after] - xy[before]), min(t - ts[before], ts[after] - t)
    near = [i for i in (before, after) if i is not None and abs(ts[i] - t) <= cfg.max_extend_s]
    if not near:
        return None
    i = min(near, key=lambda i: abs(ts[i] - t))
    return xy[i], abs(ts[i] - t)


def recover_part(
    rows: pd.DataFrame, boxes: pd.DataFrame, frames: pd.DataFrame, cfg: RecoverConfig
) -> pd.DataFrame:
    """rows: the lineup rows of one live stretch (frame, t, player, team_id, x, y, boxes);
    boxes: player detections of the same frames (frame, x, y, boxes); frames: frame, t of
    the stretch. -> recovered rows (frame, t, player, team_id, x, y, boxes, recovered=True)."""
    if rows.empty or boxes.empty:
        return rows.iloc[:0].assign(recovered=[])
    taken = _boxkey(rows[["frame", *BOX]]).assign(_t=1)
    left = _boxkey(boxes).merge(taken, on=["frame", *BOX], how="left")
    left = left[left["_t"].isna()].drop(columns="_t")
    team = rows.drop_duplicates("player").set_index("player")["team_id"]
    paths = {
        p: (g["t"].to_numpy(float), g[["x", "y"]].to_numpy(float), set(g["frame"]))
        for p, g in rows.sort_values("t").groupby("player")
    }
    ft = frames.drop_duplicates("frame").set_index("frame")["t"]
    found = []
    for f, cand in left.groupby("frame"):
        if f not in ft.index:
            continue
        t = float(ft[f])
        claims = []
        for p, (ts, xy, fs) in paths.items():
            if f in fs:
                continue
            pr = _predict(ts, xy, t, cfg)
            if pr is None:
                continue
            pos, dt = pr
            r = min(cfg.base_radius_m + cfg.speed_m_s * dt, cfg.max_radius_m)
            d = np.hypot(cand["x"].to_numpy() - pos[0], cand["y"].to_numpy() - pos[1])
            claims += [(float(d[j]), p, j) for j in np.flatnonzero(d <= r)]
        claims.sort()
        used_p, used_j = set(), set()
        for k, (d, p, j) in enumerate(claims):
            if p in used_p or j in used_j:
                continue
            rival = [c for c in claims[k + 1 :] if c[2] == j and c[1] not in used_p]
            if rival and rival[0][0] - d < cfg.ambiguity_m:
                used_j.add(j)  # two slots want this box about equally: nobody gets it
                continue
            used_p.add(p)
            used_j.add(j)
            b = cand.iloc[j]
            found.append(
                {
                    "frame": f,
                    "t": t,
                    "player": p,
                    "team_id": team[p],
                    "x": float(b["x"]),
                    "y": float(b["y"]),
                    **{c: float(b[c]) for c in BOX},
                }
            )
    cols = ["frame", "t", "player", "team_id", "x", "y", *BOX]
    return pd.DataFrame(found, columns=cols).assign(recovered=True)


def recover_lineups(
    lineups: pd.DataFrame,
    boxes: pd.DataFrame,
    poss: pd.DataFrame,
    frames: pd.DataFrame,
    cfg: RecoverConfig,
) -> pd.DataFrame:
    """Lineup rows (possession_id, part, player, ...) plus the recovered rows, with a
    `recovered` flag. boxes: every player detection (frame, x, y, boxes)."""
    out = [lineups.assign(recovered=False)]
    if not cfg.enabled:
        return out[0]
    by_id = poss.set_index("possession_id")
    for (pid, part), g in lineups.groupby(["possession_id", "part"]):
        a, b = by_id["parts"][pid][part]
        fr = frames.loc[(frames["t"] >= a) & (frames["t"] < b), ["frame", "t"]]
        bx = boxes[boxes["frame"].isin(fr["frame"])]
        r = recover_part(g, bx, fr, cfg)
        if len(r):
            out.append(r.assign(possession_id=pid, part=part))
    return (
        pd.concat(out, ignore_index=True)
        .sort_values(["possession_id", "part", "frame"])
        .reset_index(drop=True)
    )


def masked_check(
    lineups: pd.DataFrame,
    boxes: pd.DataFrame,
    poss: pd.DataFrame,
    frames: pd.DataFrame,
    cfg: RecoverConfig,
    *,
    share: float = 0.1,
    run_s: tuple[float, float] = (0.2, 1.0),
    seed: int = 0,
) -> dict:
    """How right is recovery? Hide runs of each slot's own boxes (about `share` of them,
    `run_s` long), recover, and count per hidden box: given back to its own slot (right),
    to another slot (wrong), or to nobody (missed); and hidden slots given another box
    (wrong box)."""
    rng = np.random.default_rng(seed)
    by_id = poss.set_index("possession_id")
    n = right = wrong = missed = wrong_box = 0
    for (pid, part), g in lineups.groupby(["possession_id", "part"]):
        a, b = by_id["parts"][pid][part]
        fr = frames.loc[(frames["t"] >= a) & (frames["t"] < b), ["frame", "t"]]
        dt = float(np.median(np.diff(np.sort(fr["t"].to_numpy())))) if len(fr) > 1 else 0.1
        hide = np.zeros(len(g), bool)
        for _, s in g.groupby("player"):
            idx = s.sort_values("t").index.to_numpy()
            k = 0
            while k < len(idx):
                if rng.random() < share * dt / np.mean(run_s):
                    m = max(1, int(round(rng.uniform(*run_s) / dt)))
                    hide[g.index.get_indexer(idx[k : k + m])] = True
                    k += m + 1
                else:
                    k += 1
        if not hide.any():
            continue
        gone = _boxkey(g[hide])
        bx = boxes[boxes["frame"].isin(fr["frame"])]
        r = _boxkey(recover_part(g[~hide], bx, fr, cfg))
        key = ["frame", *BOX]
        back = gone.merge(r[[*key, "player"]], on=key, how="left", suffixes=("", "_rec"))
        n += len(gone)
        right += int((back["player_rec"] == back["player"]).sum())
        wrong += int((back["player_rec"].notna() & (back["player_rec"] != back["player"])).sum())
        missed += int(back["player_rec"].isna().sum())
        mine = gone[["frame", "player"]].merge(r[["frame", "player", *BOX]], on=["frame", "player"])
        if len(mine):
            same = mine.merge(gone[key], on=key, how="left", indicator=True)
            wrong_box += int((same["_merge"] == "left_only").sum())
    return {
        "hidden": n,
        "right": right / n if n else np.nan,
        "wrong_slot": wrong / n if n else np.nan,
        "missed": missed / n if n else np.nan,
        "wrong_box": wrong_box / n if n else np.nan,
    }
