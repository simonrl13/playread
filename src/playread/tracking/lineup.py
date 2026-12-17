"""Player ids that last a possession: join track fragments into at most five players a team.

`stitch.py` links a track that ends to one that starts within ~2 s nearby. Over a possession
players also disappear for longer (behind others, out of the picture), and the same player may
carry two tracks at once. Here the unit is one live stretch of a possession (ids restart after
a stoppage: nobody is tracked while the broadcast shows something else). The fragments of one
team are joined into the five paths that cover the most player time, jumps between fragments
costing more the less plausible they are (an exact minimum-cost flow, not a greedy choice).
Ids are "A".."E" per team within the stretch, not names.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LineupConfig:
    players: int = 5
    max_gap_s: float = 10.0  # longest gap bridged inside a possession
    base_radius_m: float = 1.5  # a fragment may restart this far away after no time ...
    speed_m_s: float = 3.0  # ... plus this much per second missing ...
    max_radius_m: float = 9.0  # ... up to this
    max_overlap_s: float = 1.5  # fragments of one player may overlap this long (double box)
    link_s: float = 1.0  # cost of a link at the edge of normal reach, in seconds of tracking
    open_s: float = 1.5  # cost of one more id: above link_s, so a returning player is linked
    sprint_m_s: float = 6.0  # farther than normal reach but possible at this speed ...
    elimination_s: float = 2.0  # ... costs this much: only used when nobody else is left
    duplicate_m: float = 0.7  # two same-team tracks this close for most of their overlap ...
    duplicate_share: float = 0.7  # ... are one player tracked twice
    split_gap_s: float = 0.35  # a track is cut where it has a hole longer than this
    min_fragment_s: float = 0.3  # shorter fragments are noise
    velocity_s: float = 0.5  # window for the velocity at a fragment's ends
    max_pred_s: float = 0.5  # extrapolate the velocity at most this long


@dataclass
class _Frag:
    eid: str
    t: np.ndarray
    xy: np.ndarray

    def end_state(self, cfg: LineupConfig, last: bool) -> tuple[np.ndarray, np.ndarray]:
        t, xy = (self.t, self.xy) if last else (self.t[::-1], self.xy[::-1])
        m = np.abs(t - t[-1]) <= cfg.velocity_s
        if m.sum() < 3 or np.ptp(t[m]) <= 0:
            return xy[-1], np.zeros(2)
        tt = t[m] - t[m].mean()
        return xy[-1], (tt @ (xy[m] - xy[m].mean(0))) / (tt @ tt)


def _drop_duplicates(frags: list[_Frag], cfg: LineupConfig) -> list[_Frag]:
    """Of two tracks that sit on the same spot while both exist, keep the longer one's
    samples and cut the overlap out of the shorter one."""
    frags = sorted(frags, key=lambda f: -len(f.t))
    kept: list[_Frag] = []
    for f in frags:
        t, xy = f.t, f.xy
        for k in kept:
            common, i, j = np.intersect1d(t, k.t, return_indices=True)
            if len(common) < 3:
                continue
            near = np.linalg.norm(xy[i] - k.xy[j], axis=1) < cfg.duplicate_m
            if near.mean() >= cfg.duplicate_share:
                m = np.ones(len(t), bool)
                m[i] = False
                t, xy = t[m], xy[m]
        if len(t) >= 2 and t[-1] - t[0] >= cfg.min_fragment_s:
            kept.append(_Frag(f.eid, t, xy))
    return kept


def link_cost(a: _Frag, b: _Frag, cfg: LineupConfig) -> float:
    """Cost, in seconds of tracked time, of saying b is the same player as a (inf: can't be).
    Near where a was heading: cheap. Out of normal reach but possible at a sprint: dear, so
    it is only used when nobody else is left (identity by elimination)."""
    gap = b.t[0] - a.t[-1]
    if gap > cfg.max_gap_s or gap < -cfg.max_overlap_s or b.t[-1] <= a.t[-1]:
        return np.inf
    overlap, gap = max(-gap, 0.0), max(gap, 0.0)
    pa, va = a.end_state(cfg, last=True)
    pb, vb = b.end_state(cfg, last=False)
    h = min(gap, cfg.max_pred_s)
    d = min(np.linalg.norm(pa + va * h - pb), np.linalg.norm(pb - vb * h - pa))
    if overlap > 0:  # both exist for a moment: compare them at the same time
        i = np.searchsorted(a.t, b.t[0])
        d = float(np.linalg.norm(a.xy[min(i, len(a.t) - 1)] - b.xy[0]))
    reach = min(cfg.base_radius_m + cfg.speed_m_s * gap, cfg.max_radius_m)
    if d <= reach:
        return float(cfg.link_s * d / reach + overlap)
    if d <= cfg.base_radius_m + cfg.sprint_m_s * gap:
        return float(cfg.elimination_s + overlap)
    return np.inf


def best_paths(
    starts_gain: np.ndarray, link: np.ndarray, k: int, open_cost: float = 0.0
) -> list[list[int]]:
    """Up to k disjoint paths through fragments 0..n-1 that maximise (gain of the fragments
    used - cost of the links used - open_cost per path): minimum-cost flow by successive
    shortest paths. Links must form no cycle (they go forward in time)."""
    n = len(starts_gain)
    src, dst = 2 * n, 2 * n + 1  # fragment i = nodes 2i (in) -> 2i + 1 (out)
    edges: list[list] = []  # u, v, capacity, cost
    out: list[list[int]] = [[] for _ in range(2 * n + 2)]

    def add(u, v, c):
        out[u].append(len(edges))
        edges.append([u, v, 1, c])
        out[v].append(len(edges))
        edges.append([v, u, 0, -c])

    for i in range(n):
        add(src, 2 * i, open_cost)
        add(2 * i, 2 * i + 1, -float(starts_gain[i]))
        add(2 * i + 1, dst, 0.0)
    for i, j in zip(*np.nonzero(np.isfinite(link)), strict=True):
        add(2 * i + 1, 2 * j, float(link[i, j]))
    for _ in range(k):
        dist = [np.inf] * (2 * n + 2)
        via = [-1] * (2 * n + 2)
        dist[src] = 0.0
        queue, queued = deque([src]), {src}
        while queue:
            u = queue.popleft()
            queued.discard(u)
            for e in out[u]:
                _, v, cap, c = edges[e]
                if cap > 0 and dist[u] + c < dist[v] - 1e-9:
                    dist[v], via[v] = dist[u] + c, e
                    if v not in queued:
                        queue.append(v)
                        queued.add(v)
        if dist[dst] >= 0:  # another path would add nothing
            break
        v = dst
        while v != src:
            e = via[v]
            edges[e][2] -= 1
            edges[e ^ 1][2] += 1
            v = edges[e][0]
    nxt, heads = {}, []
    for e in range(0, len(edges), 2):
        u, v, cap, _ = edges[e]
        if cap == 0:
            if u == src:
                heads.append(v // 2)
            elif u % 2 == 1 and v < 2 * n:
                nxt[u // 2] = v // 2
    paths = []
    for h in heads:
        path = [h]
        while path[-1] in nxt:
            path.append(nxt[path[-1]])
        paths.append(path)
    return paths


def assign_lineup(rows: pd.DataFrame, cfg: LineupConfig) -> pd.Series:
    """rows: one team in one possession (entity_id, t, x, y). -> slot 0..players-1 per row,
    -1 for rows left out (duplicates, noise, a sixth player)."""
    slot = pd.Series(-1, index=rows.index)
    frags = []
    for eid, g in rows.sort_values("t").groupby("entity_id"):
        g = g.drop_duplicates("t")
        t, xy = g["t"].to_numpy(float), g[["x", "y"]].to_numpy(float)
        # cut at holes: somebody else may have been tracked under another id meanwhile
        for part in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > cfg.split_gap_s) + 1):
            frags.append(_Frag(str(eid), t[part], xy[part]))
    frags = sorted(_drop_duplicates(frags, cfg), key=lambda f: f.t[0])
    n = len(frags)
    if n == 0:
        return slot
    step = float(np.median(np.concatenate([np.diff(f.t) for f in frags])))
    gain = np.array([len(f.t) * step for f in frags])
    link = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            link[i, j] = link_cost(frags[i], frags[j], cfg)
    paths = best_paths(gain, link, cfg.players, cfg.open_s)
    paths.sort(key=lambda p: -sum(gain[k] for k in p))
    key = {(frags[k].eid, t): s for s, p in enumerate(paths) for k in p for t in frags[k].t}
    slot[:] = [key.get((str(e), t), -1) for e, t in zip(rows["entity_id"], rows["t"], strict=True)]
    # overlap between linked fragments: one row per slot and time
    dup = slot[slot >= 0].to_frame("s").assign(t=rows["t"]).duplicated(["s", "t"])
    slot[dup[dup].index] = -1
    return slot


def possession_lineups(
    tracking: pd.DataFrame, possessions: pd.DataFrame, cfg: LineupConfig
) -> pd.DataFrame:
    """tracking rows (players) x possessions (possession_id, parts = [(t0, t1), ...] live
    stretches) -> the rows kept, with `possession_id`, `part` and `player`
    ("<team_id>:<A..E>"), one row per player and frame."""
    # interpolated rows carry a computed time: one time per frame, so equal frames compare equal
    tr = tracking.assign(t=tracking.groupby("frame")["t"].transform("first")).sort_values("t")
    t = tr["t"].to_numpy(float)
    parts = []
    for p in possessions.itertuples():
        for n, (a, b) in enumerate(p.parts):
            w = tr.iloc[np.searchsorted(t, a) : np.searchsorted(t, b, "right")]
            for team, g in w.groupby("team_id"):
                s = assign_lineup(g, cfg)
                g = g[s >= 0]
                names = [f"{team}:{chr(65 + k)}" for k in s[s >= 0]]
                parts.append(g.assign(possession_id=p.possession_id, part=n, player=names))
    if not parts:
        return tr.iloc[:0].assign(possession_id=[], part=[], player=[])
    return pd.concat(parts, ignore_index=True)
