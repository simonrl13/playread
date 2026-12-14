"""Broadcast overlays (scorebug, channel logos): detections inside them are dropped, and
detections touching them -- or cut by the frame edge -- are flagged `truncated`: their box
bottom is not the feet, so their court position is unreliable."""

from __future__ import annotations

import numpy as np


def scale_boxes(boxes, frame_size, ref_size=(1280, 720)) -> np.ndarray:
    """(N, 4) overlay boxes given at `ref_size` (w, h) -> pixels of a `frame_size` frame."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    sx, sy = frame_size[0] / ref_size[0], frame_size[1] / ref_size[1]
    return b * [sx, sy, sx, sy]


def overlay_flags(
    xyxy: np.ndarray,
    overlays: np.ndarray,
    frame_size: tuple[int, int],
    *,
    inside_frac: float = 0.5,
    border_px: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """-> (inside, truncated) per box. inside: >= `inside_frac` of the box area under one
    overlay. truncated: overlaps an overlay at all, or touches the left / right / bottom edge
    of the frame (the top edge only cuts heads)."""
    xyxy = np.asarray(xyxy, float).reshape(-1, 4)
    w, h = frame_size
    area = np.maximum((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]), 1e-6)
    inside = np.zeros(len(xyxy), bool)
    touch = np.zeros(len(xyxy), bool)
    for ox0, oy0, ox1, oy1 in np.asarray(overlays, float).reshape(-1, 4):
        iw = np.clip(np.minimum(xyxy[:, 2], ox1) - np.maximum(xyxy[:, 0], ox0), 0, None)
        ih = np.clip(np.minimum(xyxy[:, 3], oy1) - np.maximum(xyxy[:, 1], oy0), 0, None)
        inter = iw * ih
        inside |= inter / area >= inside_frac
        touch |= inter > 0
    edge = (xyxy[:, 0] <= border_px) | (xyxy[:, 2] >= w - border_px) | (xyxy[:, 3] >= h - border_px)
    return inside, (touch | edge) & ~inside
