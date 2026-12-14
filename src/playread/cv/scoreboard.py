"""Game clock from the broadcast scorebug, without an OCR dependency.

The NBB scorebug draws the game clock ("M:SS", or "SS.t" in the last minute) and the period
("1P".."4P") in a fixed font at a fixed place. Characters are cut out by thresholding +
connected components and recognized by nearest template; templates are glyphs cut from the
footage itself and labelled once (`scripts/clock_templates.py`). Readings are then checked for
self-consistency (a running clock goes down 1 s per second), which is also the metric.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

GLYPH = (10, 16)  # normalized glyph size (w, h)


@dataclass(frozen=True)
class ClockConfig:
    # boxes (x0, y0, x1, y1) at ref_size; scaled to the frame
    ref_size: tuple = (1280, 720)
    clock_box: tuple = (858, 636, 931, 658)
    period_box: tuple = (864, 662, 892, 682)
    threshold: int = 150  # white text on the dark scorebug
    min_digit_h: int = 10  # px at ref_size; smaller blobs are ':' / '.'
    max_dist: float = 0.35  # mean abs. pixel difference to the nearest template (0..1)
    # live / clock-running segments
    sample_hz: float = 2.0
    span_s: float = 4.0  # compare reads this far apart (the display shows whole seconds)
    max_gap_s: float = 6.0  # ... or up to this much further when reads in between are missing
    min_run_s: float = 3.0
    rate_tol: float = 0.35  # |d clock / d t + 1| below this = running
    period_s: float = 600.0  # FIBA quarter


@dataclass
class Templates:
    glyphs: np.ndarray = field(default_factory=lambda: np.zeros((0, GLYPH[1] * GLYPH[0])))
    labels: list = field(default_factory=list)


def load_templates(path) -> Templates:
    z = np.load(path)
    return Templates(glyphs=z["glyphs"].astype(np.float32), labels=[str(x) for x in z["labels"]])


def _scale(box, shape, ref):
    sx, sy = shape[1] / ref[0], shape[0] / ref[1]
    x0, y0, x1, y1 = box
    return int(x0 * sx), int(y0 * sy), int(np.ceil(x1 * sx)), int(np.ceil(y1 * sy))


def glyphs(img: np.ndarray, box, cfg: ClockConfig) -> list[tuple[float, np.ndarray | None]]:
    """Characters in `box`, left to right: (x center, normalized glyph vector) for digits and
    (x center, None) for small marks (':' or '.'). The vector is in [0, 1]."""
    x0, y0, x1, y1 = _scale(box, img.shape, cfg.ref_size)
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    sy = img.shape[0] / cfg.ref_size[1]
    bw = (g > cfg.threshold).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(bw, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 3:
            continue
        if h >= cfg.min_digit_h * sy:
            crop = g[y : y + h, x : x + w].astype(np.float32)
            v = cv2.resize(crop, GLYPH, interpolation=cv2.INTER_AREA).ravel()
            v = (v - v.min()) / max(v.max() - v.min(), 1.0)
            out.append((float(cen[i][0]), v))
        elif h <= 0.6 * cfg.min_digit_h * sy and y + h >= 0.3 * g.shape[0]:
            out.append((float(cen[i][0]), None))
    return sorted(out, key=lambda p: p[0])


def classify(v: np.ndarray, tpl: Templates, cfg: ClockConfig) -> str | None:
    if not len(tpl.labels):
        return None
    d = np.abs(tpl.glyphs - v).mean(axis=1)
    k = int(np.argmin(d))
    return tpl.labels[k] if d[k] <= cfg.max_dist else None


def parse_clock(chars: list[str | None]) -> float | None:
    """'M', ':', 'S', 'S' -> seconds; 'S', 'S', '.', 't' -> seconds. None marks a small blob,
    '?' an unrecognized digit."""
    s = "".join("." if c is None else c for c in chars)
    if "?" in s:
        return None
    if s.count(".") == 2 and ".." in s:  # colon = two stacked dots
        s = s.replace("..", ":")
    try:
        if ":" in s:
            m, sec = s.split(":")
            if len(sec) != 2 or not m or int(sec) > 59 or int(m) > 10:
                return None
            return int(m) * 60 + int(sec)
        if s.count(".") == 1:
            a, b = s.split(".")
            if not a or len(b) != 1 or float(s) >= 60:
                return None
            return float(s)
    except ValueError:
        return None
    return None


def read_clock(img: np.ndarray, tpl: Templates, cfg: ClockConfig) -> float | None:
    chars = [
        None if v is None else (classify(v, tpl, cfg) or "?")
        for _, v in glyphs(img, cfg.clock_box, cfg)
    ]
    return parse_clock(chars) if chars else None


def read_period(img: np.ndarray, tpl: Templates, cfg: ClockConfig) -> int | None:
    g = [v for _, v in glyphs(img, cfg.period_box, cfg) if v is not None]
    if not g:
        return None
    c = classify(g[0], tpl, cfg)
    return int(c) if c is not None and c.isdigit() and 1 <= int(c) <= 4 else None


def running_segments(reads: pd.DataFrame, cfg: ClockConfig) -> pd.DataFrame:
    """reads: t (video s), clock (s left, NaN if unreadable), period. -> clock-running runs
    (t0, t1, period, clock0, clock1) and, per read, `running`. A read is running when the clock
    drops at ~1 s/s against its readable neighbours."""
    r = reads.sort_values("t").reset_index(drop=True)
    ok = r["clock"].notna().to_numpy()
    t, c = r["t"].to_numpy(float), r["clock"].to_numpy(float)
    run = np.zeros(len(r), bool)
    idx = np.flatnonzero(ok)
    ti = t[idx]
    for k, a in enumerate(idx):
        j = k + int(np.searchsorted(ti[k:], t[a] + cfg.span_s))
        if j >= len(idx):
            break
        b = idx[j]
        dt = t[b] - t[a]
        if dt <= cfg.span_s + cfg.max_gap_s and abs((c[b] - c[a]) / dt + 1) < cfg.rate_tol:
            run[a : b + 1] = True
    r["running"] = run
    rows = []
    edges = np.flatnonzero(np.diff(np.r_[0, run.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        # the 4 s pairs blur the edges: a run starts at the last read still showing its first
        # value and ends at the first read showing its last value (stopped stretches go)
        ra = [i for i in range(a, b) if ok[i]]
        if ra:
            a2 = max(i for i in ra if c[i] == c[ra[0]])
            b2 = min(i for i in ra if c[i] == c[ra[-1]]) + 1
            if b2 > a2:
                r.loc[a : a2 - 1, "running"] = False
                r.loc[b2 : b - 1, "running"] = False
                a, b = a2, b2
        if t[b - 1] - t[a] < cfg.min_run_s:
            r.loc[a : b - 1, "running"] = False
            continue
        per = r["period"].iloc[a:b].mode()
        rows.append(
            dict(
                t0=t[a],
                t1=t[b - 1],
                period=int(per.iloc[0]) if len(per) else None,
                clock0=c[a],
                clock1=c[b - 1],
            )
        )
    runs = drop_out_of_order(pd.DataFrame(rows))
    if len(runs) < len(rows):  # reads of dropped runs are not live
        keep = np.zeros(len(r), bool)
        for x in runs.itertuples():
            keep |= (t >= x.t0) & (t <= x.t1)
        r["running"] &= keep
    return r, runs


def drop_out_of_order(runs: pd.DataFrame, clock_tol: float = 1.0) -> pd.DataFrame:
    """Keep the chain of runs (in video order) that is consistent in game order -- period never
    decreases, and within a period the clock never goes up -- with the most total duration.
    Drops e.g. other games' highlights with their own scorebug shown during halftime."""
    if runs.empty or "period" not in runs:
        return runs
    per = runs["period"].to_numpy(float)
    c0, c1 = runs["clock0"].to_numpy(float), runs["clock1"].to_numpy(float)
    w = (runs["t1"] - runs["t0"]).to_numpy(float)
    n = len(runs)
    best, prev = w.copy(), np.full(n, -1)
    for j in range(n):
        for i in range(j):
            ok = per[j] > per[i] or (per[j] == per[i] and c0[j] <= c1[i] + clock_tol)
            if ok and best[i] + w[j] > best[j]:
                best[j], prev[j] = best[i] + w[j], i
    keep, k = [], int(np.nanargmax(best))
    while k >= 0:
        keep.append(k)
        k = prev[k]
    return runs.iloc[sorted(keep)].reset_index(drop=True)


def game_time(t: np.ndarray, runs: pd.DataFrame, cfg: ClockConfig) -> np.ndarray:
    """Game seconds since tip-off for video times `t` inside running runs (NaN elsewhere):
    (period - 1) * period_s + (period_s - clock), with the clock linear inside a run."""
    out = np.full(len(t), np.nan)
    for r in runs.itertuples():
        if r.period is None or pd.isna(r.period):
            continue
        m = (t >= r.t0) & (t <= r.t1)
        clock = r.clock0 - (t[m] - r.t0)
        out[m] = (r.period - 1) * cfg.period_s + (cfg.period_s - clock)
    return out


def clock_at(t: np.ndarray, runs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(period, game clock seconds left) for video times `t` inside running runs, NaN
    elsewhere -- the `period` / `game_clock` columns the SportVU loader provides."""
    per = np.full(len(t), np.nan)
    clock = np.full(len(t), np.nan)
    for r in runs.itertuples():
        m = (t >= r.t0) & (t <= r.t1)
        clock[m] = r.clock0 - (t[m] - r.t0)
        per[m] = np.nan if r.period is None or pd.isna(r.period) else r.period
    return per, clock
