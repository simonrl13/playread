"""Shot clock and scores from the NBB scorebug, with digit templates cut from the footage.

Same idea as the game clock (`scoreboard.py`), on saved crops (`scripts/bug_crops.py`): cut
the digits out, name them by the nearest template. Single reads can be wrong, so the series
are then cleaned with what must hold in a game: a score only goes up, by 1 to 3 at a time.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

GLYPH = (12, 18)  # normalized digit size (w, h)
BLANK = -1  # plate visible, no digits (shot clock switched off)


def text_mask(crop: np.ndarray, kind: str) -> tuple[np.ndarray, bool]:
    """(digit brightness 0..255, plate visible). Shot clock: white digits on red; score:
    black digits on white."""
    b, g, r = (crop[..., k].astype(int) for k in range(3))
    if kind == "shot":
        inner = (slice(6, -6), slice(6, -4))
        red_or_white = (r > 110) & ((g < 90) | (g > 150))
        return g.clip(0, 255).astype(np.uint8), bool(red_or_white[inner].mean() > 0.75)
    light = np.minimum(np.minimum(b, g), r)
    plate = (light > 200) | (np.maximum(np.maximum(b, g), r) < 130)
    inner = (slice(6, -8), slice(6, -6))
    ok = plate[inner].mean() > 0.8 and (light[inner] > 200).mean() > 0.4
    return (255 - light).astype(np.uint8), bool(ok)


def digit_glyphs(crop: np.ndarray, kind: str) -> list[np.ndarray] | None:
    """Digits left to right as normalized vectors; None if the plate isn't visible."""
    m, ok = text_mask(crop, kind)
    if not ok:
        return None
    x0, x1, y0, y1 = (4, 40, 3, 26) if kind == "shot" else (3, 79, 4, 46)
    m = m[y0:y1, x0:x1]
    n, _, st, cen = cv2.connectedComponentsWithStats((m > 140).astype(np.uint8), connectivity=8)
    lo, hi = (11, 20) if kind == "shot" else (18, 36)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if lo <= h <= hi and 2 <= w <= h * 1.1 and area >= 0.2 * w * h:
            # keep the shape, not the stretch: "1" stays narrow
            c = m[y : y + h, x : x + w].astype(np.float32)
            nw = max(1, round(w * GLYPH[1] / h))
            c = cv2.resize(c, (min(nw, GLYPH[0]), GLYPH[1]), interpolation=cv2.INTER_AREA)
            pad = GLYPH[0] - c.shape[1]
            c = np.pad(c, ((0, 0), (pad // 2, pad - pad // 2)))
            out.append((cen[i][0], (c / max(c.max(), 1)).ravel()))
    return [v for _, v in sorted(out, key=lambda p: p[0])]


def read_number(
    crop: np.ndarray, kind: str, glyphs: np.ndarray, labels: np.ndarray, max_dist: float = 0.2
) -> float:
    """The number shown; BLANK if the plate has no digits; NaN if unreadable or not visible."""
    d = digit_glyphs(crop, kind)
    if d is None:
        return np.nan
    if not d:
        return BLANK
    s = ""
    for v in d:
        e = np.abs(glyphs - v).mean(axis=1)
        k = int(np.argmin(e))
        if e[k] > max_dist or labels[k] < 0:
            return np.nan
        s += str(int(labels[k]))
    return float(s) if len(s) <= 3 else np.nan


def clean_score(reads: np.ndarray, t: np.ndarray, max_step: int = 3) -> np.ndarray:
    """Score at each sample: the longest chain of reads that never goes down, held between
    reads. Steps larger than `max_step` are allowed only across a gap in the reads (score
    changed while the bug was hidden); reads off the chain are ignored."""
    r, t = np.asarray(reads, float), np.asarray(t, float)
    # runs of equal consecutive reads, weighted by length
    idx = np.flatnonzero(np.isfinite(r) & (r >= 0))
    runs: list[list] = []  # value, first, last, n
    for i in idx:
        if runs and runs[-1][0] == r[i]:
            runs[-1][2], runs[-1][3] = i, runs[-1][3] + 1
        else:
            runs.append([r[i], i, i, 1])
    runs = [x for x in runs if x[3] >= 2]
    if not runs:
        return np.full(len(r), np.nan)
    n = len(runs)
    best, prev = [x[3] for x in runs], [-1] * n
    for j in range(n):
        for i in range(j):
            up = runs[j][0] - runs[i][0]
            gap = t[runs[j][1]] - t[runs[i][2]]
            if 0 <= up <= max_step + 2 * (gap > 3) * gap and best[i] + runs[j][3] > best[j]:
                best[j], prev[j] = best[i] + runs[j][3], i
    k, chain = int(np.argmax(best)), []
    while k >= 0:
        chain.append(runs[k])
        k = prev[k]
    out = np.full(len(r), np.nan)
    for v, a, b, _ in chain:
        out[a : b + 1] = v
    return pd.Series(out).ffill().bfill().to_numpy()
