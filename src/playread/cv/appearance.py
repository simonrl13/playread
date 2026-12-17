"""Jersey colour of a player from the part of the torso nobody stands in front of.

The first version took the median colour of the torso area of the box; where two opponents
overlap, that area shows the other player's jersey and the track changes team. Here the boxes
of people nearer the camera (lower box bottom) are cut out first, and the reading comes with
the share of torso that was visible, so covered moments can count less.
"""

from __future__ import annotations

import cv2
import numpy as np

TORSO = (0.16, 0.50, 0.22, 0.78)  # top, bottom, left, right as shares of the box


def visible_mask(box: np.ndarray, others: np.ndarray, shape: tuple[int, int]) -> tuple:
    """(y0, y1, x0, x1, mask) of the torso area inside the image; mask False where a box of
    somebody nearer the camera covers it."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    ya, yb = int(max(y0 + TORSO[0] * h, 0)), int(min(y0 + TORSO[1] * h, shape[0]))
    xa, xb = int(max(x0 + TORSO[2] * w, 0)), int(min(x0 + TORSO[3] * w, shape[1]))
    m = np.ones((max(yb - ya, 0), max(xb - xa, 0)), bool)
    for ox0, oy0, ox1, oy1 in others:
        if oy1 > y1:
            m[
                max(int(oy0) - ya, 0) : max(int(oy1) - ya, 0),
                max(int(ox0) - xa, 0) : max(int(ox1) - xa, 0),
            ] = False
    return ya, yb, xa, xb, m


def jersey_reading(lab: np.ndarray, box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """lab: OpenCV Lab image. -> visible share of the torso, then shares of the visible pixels
    that are white-ish, black-ish and red-ish (referees)."""
    ya, yb, xa, xb, m = visible_mask(box, others, lab.shape[:2])
    if m.size == 0 or m.sum() < 20:
        return np.array([0.0, np.nan, np.nan, np.nan])
    p = lab[ya:yb, xa:xb][m].astype(int)
    light, a, b = p[:, 0], p[:, 1] - 128, p[:, 2] - 128
    chroma = np.hypot(a, b)
    white = (light > 140) & (chroma < 22)
    black = (light < 75) & (chroma < 18)
    red = (a > 18) & (light < 130)
    return np.array([m.mean(), white.mean(), black.mean(), red.mean()])


def person_jpeg(img: np.ndarray, box: np.ndarray, size: tuple[int, int] = (64, 128)) -> bytes:
    x0, y0, x1, y1 = (int(max(v, 0)) for v in box)
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        crop = np.zeros((8, 4, 3), np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.resize(crop, size, interpolation=cv2.INTER_AREA))
    return buf.tobytes()
