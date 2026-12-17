"""Training labels for the ball from its own path through time.

There is one ball in play. Within a live stretch the best chain of candidates (confident ones
count most, jumps faster than a ball can fly are not allowed) is the ball; weak candidates on
that chain are balls the detector nearly missed, and candidates off the chain are something
else (heads, shoes, logos). That gives labels for exactly the cases the detector finds hard.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BOX = ["x0", "y0", "x1", "y1"]


@dataclass(frozen=True)
class BallChainConfig:
    max_px: float = 45.0  # farthest move per video frame (1280 px wide picture, 30 fps)
    base_px: float = 12.0  # ... plus this much
    max_gap: int = 20  # frames a chain may jump over
    gap_cost: float = 0.12  # per frame jumped over
    move_cost: float = 0.6  # of a move at the limit
    conf_offset: float = 2.2  # added to the log odds of the confidence
    anchor_conf: float = 0.5  # candidates that count as certain when supported ...
    support: int = 3  # ... by another chain member this many frames away at most
    weak_px: float = 10.0  # a weak member must lie this close to the line between anchors
    weak_gap: int = 8  # ... anchors at most this far apart (frames)


def best_chain(c: pd.DataFrame, cfg: BallChainConfig) -> np.ndarray:
    """c: candidates of one stretch sorted by frame. -> positions (row numbers) on the chain
    with the highest total gain."""
    n = len(c)
    if not n:
        return np.empty(0, int)
    f = c["frame"].to_numpy()
    xy = np.column_stack([(c["x0"] + c["x1"]) / 2, (c["y0"] + c["y1"]) / 2])
    p = np.clip(c["conf"].to_numpy(float), 0.01, 0.99)
    gain = np.log(p / (1 - p)) + cfg.conf_offset
    best, prev = gain.copy(), np.full(n, -1)
    top, top_at = np.full(n, -np.inf), np.full(n, -1)  # best chain end up to row i
    for i in range(n):
        lo, hi = np.searchsorted(f, [f[i] - cfg.max_gap, f[i]])
        if hi > lo:
            dt = f[i] - f[lo:hi]
            move = np.linalg.norm(xy[lo:hi] - xy[i], axis=1) / (cfg.base_px + cfg.max_px * dt)
            s = best[lo:hi] - cfg.gap_cost * (dt - 1) - cfg.move_cost * move
            s[move > 1] = -np.inf
            k = int(np.argmax(s))
            if s[k] > 0:
                best[i], prev[i] = gain[i] + s[k], lo + k
        # or start over after a longer break, keeping what was collected before
        if lo > 0 and top[lo - 1] > 0:
            s = top[lo - 1] - cfg.gap_cost * cfg.max_gap
            if s > 0 and gain[i] + s > best[i]:
                best[i], prev[i] = gain[i] + s, top_at[lo - 1]
        better = i == 0 or best[i] > top[i - 1]
        top[i], top_at[i] = (best[i], i) if better else (top[i - 1], top_at[i - 1])
    out, k = [], int(np.argmax(best))
    while k >= 0:
        out.append(k)
        k = prev[k]
    return np.array(out[::-1])


def label_chain(c: pd.DataFrame, cfg: BallChainConfig) -> pd.DataFrame:
    """Candidates of one stretch -> the rows on the chain with `kind`: "anchor" (confident and
    supported by a neighbour), "weak" (low confidence but on the line between two close
    anchors) or "open" (on the chain, not certain enough to train on)."""
    c = c.sort_values(["frame", "conf"]).reset_index(drop=True)
    r = c.iloc[best_chain(c, cfg)].reset_index(drop=True)
    if r.empty:
        return r.assign(kind=[])
    f = r["frame"].to_numpy()
    strong = r["conf"].to_numpy() >= cfg.anchor_conf
    d = np.diff(f)
    near = np.r_[False, d <= cfg.support] | np.r_[d <= cfg.support, False]
    anchor = strong & near
    kind = np.where(anchor, "anchor", "open").astype(object)
    xy = np.column_stack([(r["x0"] + r["x1"]) / 2, (r["y0"] + r["y1"]) / 2])
    a = np.flatnonzero(anchor)
    for i in np.flatnonzero(~anchor):
        j = np.searchsorted(a, i)
        if 0 < j < len(a):
            p, q = a[j - 1], a[j]
            if f[q] - f[p] <= cfg.weak_gap:
                w = (f[i] - f[p]) / (f[q] - f[p])
                if np.linalg.norm(xy[p] + w * (xy[q] - xy[p]) - xy[i]) <= cfg.weak_px:
                    kind[i] = "weak"
    return r.assign(kind=kind)


def gaps(r: pd.DataFrame, max_gap: int) -> pd.DataFrame:
    """Frames between two neighbouring anchors with nothing on the chain: frame and the box
    the ball would have on a straight line. It may be hidden there, so these are questions
    for a person, not labels."""
    a = r[r["kind"] == "anchor"]
    f, b, rows = a["frame"].to_numpy(), a[BOX].to_numpy(float), []
    seen = set(r["frame"])
    for k in np.flatnonzero((np.diff(f) > 1) & (np.diff(f) <= max_gap)):
        for g in range(f[k] + 1, f[k + 1]):
            if g not in seen:
                w = (g - f[k]) / (f[k + 1] - f[k])
                rows.append((g, *((1 - w) * b[k] + w * b[k + 1])))
    return pd.DataFrame(rows, columns=["frame", *BOX])
