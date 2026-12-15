import numpy as np
import pandas as pd
import pytest

from tests import CV_SKIP

cv2 = pytest.importorskip("cv2", reason=CV_SKIP)

from playread.court.homography import project  # noqa: E402
from playread.court.keypoints import keypoint_court_positions  # noqa: E402
from playread.court.spec import FIBA  # noqa: E402
from playread.cv.kp_calib import (  # noqa: E402
    cut_segments,
    keypoint_calibration,
    reproject_dets,
)

IMG = (1280, 720)


def view(dx: float = 0.0) -> np.ndarray:
    L, W = FIBA.half_length, FIBA.half_width
    court = np.float32([[-L, -W], [L, -W], [L, W], [-L, W]])
    img = np.float32([[-300, 690], [1580, 690], [1100, 150], [180, 150]])
    H = cv2.getPerspectiveTransform(court, img)
    return H @ np.array([[1, 0, dx], [0, 1, 0], [0, 0, 1]])


def kpts_of(H):
    c = keypoint_court_positions(FIBA)
    k = np.full((33, 2), np.nan)
    ok = np.isfinite(c).all(1)
    k[ok] = project(H, c[ok])
    inside = (k[:, 0] >= 0) & (k[:, 0] < IMG[0]) & (k[:, 1] >= 0) & (k[:, 1] < IMG[1])
    k[~inside] = np.nan
    conf = np.where(np.isfinite(k).all(1), 0.9, 0.0)
    return np.nan_to_num(k), conf


def test_cut_segments():
    assert cut_segments(np.array([0.9, 0.1, 0.1, 0.8, 0.2]), 0.5).tolist() == [0, 0, 0, 1, 1]
    assert cut_segments(np.array([0.1, 0.1]), 0.5).tolist() == [0, 0]


def test_calibration_marks_fits_gaps_fallback_and_lost():
    n = 8
    frames = pd.DataFrame({"frame": np.arange(n) * 3, "t": np.arange(n) / 10.0, "cut": 0.0})
    frames.loc[6, "cut"] = 1.0  # a cut before frame row 6
    good = kpts_of(view())
    none = (np.zeros((33, 2)), np.zeros(33))
    seq = [good, good, none, good, good, good, none, none]
    cam = view(0.3).ravel().tolist()
    fallback = pd.Series([None] * 7 + [cam])
    out = keypoint_calibration(
        frames, [k for k, _ in seq], [c for _, c in seq], FIBA, IMG, max_gap=2, fallback=fallback
    )
    assert out["how"].tolist() == ["kp", "kp", "kp_interp", "kp", "kp", "kp", "lost", "camera"]
    H = np.asarray(out["H"][2]).reshape(3, 3)
    p = np.array([[-8.0, 1.0]])
    assert project(H, p) == pytest.approx(project(view(), p), abs=1e-3)


def test_reproject_dets():
    H = view()
    feet = project(H, np.array([[2.0, -3.0]]))[0]
    dets = pd.DataFrame(
        {
            "frame": [0, 0, 3],
            "cls": ["player", "ball", "player"],
            "x0": [feet[0] - 20, 0, 10],
            "y0": [feet[1] - 80, 0, 10],
            "x1": [feet[0] + 20, 5, 20],
            "y1": [feet[1], 5, 40],
            "x": [99.0, 99.0, 99.0],
            "y": [99.0, 99.0, 99.0],
        }
    )
    frames = pd.DataFrame({"frame": [0, 3], "H": [H.ravel().tolist(), None]})
    out = reproject_dets(dets, frames)
    assert out.loc[0, ["x", "y"]].tolist() == pytest.approx([2.0, -3.0], abs=1e-6)
    assert np.isnan(out.loc[1, "x"]) and np.isnan(out.loc[2, "x"])
