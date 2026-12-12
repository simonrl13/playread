"""Shot boundaries and game-camera filter (heuristics; upgrade to a classifier if needed).

- `cut_score`: 1 - correlation of HSV histograms of consecutive frames; a cut when high.
- `floor_ratio`: share of wood-floor colored pixels in the lower 2/3 of the frame — wide
  game views are mostly floor; crowd, close-ups and graphics are not.
The baseline's decision "is this a usable game view" is: the camera tracker is calibrated.
"""

from __future__ import annotations

import cv2
import numpy as np


def hsv_hist(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 16], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def cut_score(prev_hist: np.ndarray | None, hist: np.ndarray) -> float:
    if prev_hist is None:
        return 0.0
    return float(1.0 - cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))


def floor_ratio(frame: np.ndarray, hue=(5, 25), min_sat=60, min_val=80) -> float:
    small = cv2.resize(frame, (320, 180))
    hsv = cv2.cvtColor(small[60:], cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] >= hue[0]) & (hsv[..., 0] <= hue[1]) & (hsv[..., 1] >= min_sat)
    return float((m & (hsv[..., 2] >= min_val)).mean())
