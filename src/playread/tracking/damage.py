"""How good must tracking be for the play detectors? Damage clean tracking (SportVU) in the
ways video tracking fails, one failure at a time, and see when detections are lost.

Works on one possession at a time (25 Hz TrackingFrame rows). The ball is put on its holder
first, because that is all the video side knows about it (no height, no flight).
A controlled simulation: it gives targets for the video tracking, not an accuracy on video.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from playread.data.schema import BALL
from playread.tracking.repair import RepairConfig, repair_track

HZ = 25.0


@dataclass(frozen=True)
class Damage:
    noise_m: float = 0.0  # position error per axis (sd), slowly varying
    noise_corr_s: float = 0.5
    missing: float = 0.0  # share of player time lost, in gaps, mostly where players meet
    gap_s: float = 1.5  # typical length of those gaps
    swaps: float = 0.0  # id swaps between two teammates per 10 s, at close encounters
    holder_unknown: float = 0.0  # share of time the ball holder is unknown, in gaps
    holder_gap_s: float = 1.0


def _gaps(rng, n: int, share: float, mean_len: float, weight: np.ndarray | None = None):
    """Boolean mask with about `share` of n samples True, in runs of ~mean_len samples whose
    centers are drawn with probability proportional to `weight`."""
    out = np.zeros(n, bool)
    if share <= 0 or n == 0:
        return out
    w = np.ones(n) if weight is None else np.asarray(weight, float)
    w = w / w.sum()
    target = min(share, 1.0) * n
    for _ in range(10 * n):
        if out.sum() >= target:
            break
        half = max(1, int(rng.exponential(mean_len) / 2))
        c = int(rng.choice(n, p=w))
        out[max(c - half, 0) : c + half + 1] = True
    return out


def holder_ball(poss: pd.DataFrame, max_dist: float = 1.0, max_z: float = 2.5) -> pd.DataFrame:
    """Replace the ball by the position of the player holding it (no ball row otherwise)."""
    ball = poss[poss["entity_id"] == BALL].drop_duplicates("frame").set_index("frame")
    pl = poss[poss["entity_id"] != BALL]
    b = ball[["x", "y", "z"]].reindex(pl["frame"]).to_numpy(float)
    d = np.hypot(pl["x"].to_numpy(float) - b[:, 0], pl["y"].to_numpy(float) - b[:, 1])
    low = np.isnan(b[:, 2]) | (b[:, 2] <= max_z)
    near = pl[(d <= max_dist) & low].assign(_d=d[(d <= max_dist) & low])
    near = near.sort_values("_d").drop_duplicates("frame").sort_values("frame").drop(columns="_d")
    held = near.assign(entity_id=BALL, team_id=BALL, z=np.nan)
    return pd.concat([pl, held], ignore_index=True)


def damage_possession(
    poss: pd.DataFrame, d: Damage, rng: np.random.Generator, repair: RepairConfig | None = None
) -> pd.DataFrame:
    """poss: rows of one possession, ball already on its holder (`holder_ball`). With
    `repair`, the damaged tracks go through the same gap filling and smoothing as the video
    tracks, and the ball follows its holder's repaired position."""
    frames = np.sort(poss["frame"].unique())
    n = len(frames)
    pl = poss[poss["entity_id"] != BALL]
    ids = sorted(pl["entity_id"].unique())
    team = pl.drop_duplicates("entity_id").set_index("entity_id")["team_id"]
    if n < 2 or len(ids) < 2:
        return poss
    P = np.stack(
        [
            pl[pl["entity_id"] == e]
            .drop_duplicates("frame")
            .set_index("frame")[["x", "y"]]
            .reindex(frames)
            .to_numpy(float)
            for e in ids
        ],
        1,
    )
    dist = np.linalg.norm(P[:, :, None] - P[:, None], axis=3)
    dist = np.where(np.isnan(dist), np.inf, dist)
    dist[:, np.arange(len(ids)), np.arange(len(ids))] = np.inf
    Q = P.copy()
    if d.noise_m > 0:
        a = np.exp(-1.0 / (d.noise_corr_s * HZ))
        e = rng.normal(0, d.noise_m, P.shape)
        for k in range(1, n):
            e[k] = a * e[k - 1] + np.sqrt(1 - a * a) * e[k]
        Q += e
    for j in range(len(ids)):
        close = 1.0 + 4.0 * (dist[:, j].min(axis=1) < 1.5)  # lost mostly where players meet
        Q[_gaps(rng, n, d.missing, d.gap_s * HZ, close), j] = np.nan
    if d.swaps > 0:
        same = np.array([[team[a] == team[b] for b in ids] for a in ids])
        meet = np.argwhere((dist < 1.5) & same[None])
        for _ in range(rng.poisson(d.swaps * n / HZ / 10)):
            if not len(meet):
                break
            k, i, j = meet[rng.integers(len(meet))]
            Q[k:, [i, j]] = Q[k:, [j, i]]
    # who holds the ball, as an index into the (swapped) tracks: the damaged track nearest to
    # the true holder; unknown while hidden or while the holder isn't tracked
    b = poss[poss["entity_id"] == BALL].drop_duplicates("frame").set_index("frame")
    b = b[["x", "y"]].reindex(frames).to_numpy(float)
    true_d = np.linalg.norm(P - b[:, None], axis=2)
    true_d = np.where(np.isnan(true_d), np.inf, true_d)
    hk = np.where(true_d.min(axis=1) < 1e-6, true_d.argmin(axis=1), -1)
    hidden = _gaps(rng, n, d.holder_unknown, d.holder_gap_s * HZ)
    holder = np.full(n, -1)
    for k in np.flatnonzero((hk >= 0) & ~hidden):
        dd = np.linalg.norm(Q[k] - P[k, hk[k]], axis=1)
        if np.isfinite(dd).any() and np.nanmin(dd) < 1.0 + 3 * d.noise_m:
            holder[k] = int(np.nanargmin(dd))
    if repair is not None:
        t = poss.drop_duplicates("frame").set_index("frame")["t"].reindex(frames).to_numpy(float)
        for j in range(len(ids)):
            Q[:, j], _ = repair_track(t, Q[:, j], repair)
        known = np.flatnonzero(holder >= 0)
        for a, c in zip(known[:-1], known[1:], strict=True):  # same holder on both sides
            if 1 < c - a <= HZ and holder[a] == holder[c]:
                holder[a:c] = holder[a]
    cols = [c for c in ("t", "game_clock", "period", "game_id") if c in poss]
    meta = poss.drop_duplicates("frame").set_index("frame")[cols].reindex(frames)
    parts = []
    for j, e in enumerate(ids):
        ok = np.isfinite(Q[:, j]).all(axis=1)
        r = meta[ok].reset_index()
        parts.append(r.assign(entity_id=e, team_id=team[e], x=Q[ok, j, 0], y=Q[ok, j, 1], z=np.nan))
    k = np.flatnonzero(holder >= 0)
    at = Q[k, holder[k]]
    k, at = k[np.isfinite(at).all(axis=1)], at[np.isfinite(at).all(axis=1)]
    r = meta.iloc[k].reset_index()
    parts.append(r.assign(entity_id=BALL, team_id=BALL, x=at[:, 0], y=at[:, 1], z=np.nan))
    return pd.concat(parts, ignore_index=True)


def match_events(truth: pd.DataFrame, found: pd.DataFrame, tol_s: float, keys=()) -> int:
    """One-to-one matches between two event tables (column t, plus equal `keys`), nearest
    first, within `tol_s`."""
    pairs = []
    for i, a in enumerate(truth.to_dict("records")):
        for j, b in enumerate(found.to_dict("records")):
            dt = abs(a["t"] - b["t"])
            if dt <= tol_s and all(a[k] == b[k] for k in keys):
                pairs.append((dt, i, j))
    used_i, used_j = set(), set()
    for _, i, j in sorted(pairs):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
    return len(used_i)
