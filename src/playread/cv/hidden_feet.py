"""Court position of players whose feet are hidden (score graphic, bottom of the picture).

The ball handler near the camera often stands behind the score graphic. The head is visible,
and how tall a player looks at a spot follows from the camera: pixels per meter there times a
constant for the game. So the feet are put where the visible head fits. Less exact than
visible feet (people crouch and jump): rows are flagged, and the error is measured on players
whose feet are visible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _to_court(H: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.stack([x, y, np.ones_like(x)], -1)
    q = np.einsum("nij,nj->ni", H, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:]


def px_per_m(H: np.ndarray, x: np.ndarray, y: np.ndarray, d: float = 4.0) -> np.ndarray:
    """Pixels per meter along the picture's horizontal at each point. H: (n, 3, 3) image ->
    court."""
    a, b = _to_court(H, x - d, y), _to_court(H, x + d, y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * d / np.linalg.norm(a - b, axis=1)


def height_factor(H: np.ndarray, boxes: np.ndarray) -> float:
    """Typical box height / (pixels per meter at the feet), from players seen whole."""
    x = (boxes[:, 0] + boxes[:, 2]) / 2
    r = (boxes[:, 3] - boxes[:, 1]) / px_per_m(H, x, boxes[:, 3])
    return float(np.nanmedian(r[np.isfinite(r)]))


def feet_from_head(
    H: np.ndarray, boxes: np.ndarray, factor: float, foot_raise: float = 0.0, steps: int = 25
) -> np.ndarray:
    """-> (n, 2) court positions; NaN where no consistent spot is found. `foot_raise`: the foot
    point is this share of the box height above the box bottom (configs/foot_error.yaml)."""
    x, top = (boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 1]
    y = boxes[:, 3].astype(float).copy()
    prev = y
    for _ in range(steps):
        prev, y = y, 0.5 * y + 0.5 * (top + factor * px_per_m(H, x, y))
    xy = _to_court(H, x, y - foot_raise * (y - top))
    xy[~(np.abs(y - prev) < 1.0) | (y <= top)] = np.nan
    return xy


def stack_h(frames: pd.DataFrame, of: pd.Series) -> np.ndarray:
    """(n, 3, 3) image -> court matrices for the rows' frames (frames["H"] is court ->
    image); NaN where the frame has no court fit."""
    none = np.full((3, 3), np.nan)
    h = {
        f: (np.linalg.inv(np.asarray(m, float).reshape(3, 3)) if m is not None else none)
        for f, m in zip(frames["frame"], frames["H"], strict=True)
    }
    return np.stack([h.get(f, none) for f in of])
