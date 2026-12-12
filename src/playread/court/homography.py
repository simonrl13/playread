"""Image <-> court homographies and named court landmarks (meters, center origin,
x along the length, +y = far sideline as seen from the main camera).

Landmark names are stable so a keypoint model (e.g. basketball-court-detection-2's 33
points) or a hand calibration can be mapped onto them.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from playread.court.spec import CourtSpec


def landmarks(spec: CourtSpec) -> dict[str, tuple[float, float]]:
    L, W = spec.half_length, spec.half_width
    kw, ftx = spec.key_width / 2, L - spec.key_length
    rx = L - spec.rim_from_baseline
    c3 = spec.three_pt_corner
    arc_join = L - spec.three_pt_corner_depth
    pts = {
        "mid_far": (0.0, W),
        "mid_near": (0.0, -W),
        "center": (0.0, 0.0),
        "cc_far": (0.0, spec.center_circle_radius),
        "cc_near": (0.0, -spec.center_circle_radius),
        "cc_left": (-spec.center_circle_radius, 0.0),
        "cc_right": (spec.center_circle_radius, 0.0),
    }
    for s, name in ((-1, "left"), (1, "right")):
        pts |= {
            f"{name}_corner_far": (s * L, W),
            f"{name}_corner_near": (s * L, -W),
            f"{name}_key_base_far": (s * L, kw),
            f"{name}_key_base_near": (s * L, -kw),
            f"{name}_ft_far": (s * ftx, kw),
            f"{name}_ft_near": (s * ftx, -kw),
            f"{name}_ft_center": (s * ftx, 0.0),
            # top of the free-throw circle (the half toward center court)
            f"{name}_ft_circle_top": (s * (ftx - spec.ft_circle_radius), 0.0),
            f"{name}_3pt_base_far": (s * L, c3),
            f"{name}_3pt_base_near": (s * L, -c3),
            f"{name}_3pt_join_far": (s * arc_join, c3),
            f"{name}_3pt_join_near": (s * arc_join, -c3),
            f"{name}_3pt_top": (s * (rx - spec.three_pt_radius), 0.0),
            f"{name}_rim": (s * rx, 0.0),
        }
    return pts


def fit_homography(
    img_pts: np.ndarray, court_pts: np.ndarray, ransac_px: float = 8.0
) -> tuple[np.ndarray, np.ndarray]:
    """Homography court -> image (3x3) and the inlier mask. Needs >= 4 points."""
    img_pts = np.asarray(img_pts, dtype=np.float64)
    court_pts = np.asarray(court_pts, dtype=np.float64)
    if len(img_pts) < 4:
        raise ValueError("need at least 4 point pairs")
    H, mask = cv2.findHomography(court_pts, img_pts, cv2.RANSAC, ransac_px)
    if H is None:
        raise ValueError("homography fit failed")
    return H, mask.ravel().astype(bool)


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to (N, 2) points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.empty((0, 2))
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def reprojection_error_px(H: np.ndarray, img_pts, court_pts) -> np.ndarray:
    return np.linalg.norm(project(H, court_pts) - np.asarray(img_pts, float), axis=1)


def court_polylines(spec: CourtSpec, n_arc: int = 40) -> list[np.ndarray]:
    """Court lines as polylines in court meters (for overlays on video frames)."""
    L, W = spec.half_length, spec.half_width
    lines = [np.array([[-L, -W], [L, -W], [L, W], [-L, W], [-L, -W]]), np.array([[0, -W], [0, W]])]
    t = np.linspace(0, 2 * math.pi, n_arc)
    r = spec.center_circle_radius
    lines.append(np.c_[r * np.cos(t), r * np.sin(t)])
    kw, c3 = spec.key_width / 2, spec.three_pt_corner
    for s in (-1, 1):
        ftx, rx = s * (L - spec.key_length), s * (L - spec.rim_from_baseline)
        lines.append(np.array([[s * L, -kw], [ftx, -kw], [ftx, kw], [s * L, kw]]))
        join = s * (L - spec.three_pt_corner_depth)
        th = math.asin(c3 / spec.three_pt_radius)
        a = np.linspace(-th, th, n_arc)
        arc = np.c_[rx - s * spec.three_pt_radius * np.cos(a), spec.three_pt_radius * np.sin(a)]
        lines.append(np.vstack([[[s * L, -c3], [join, -c3]], arc, [[join, c3], [s * L, c3]]]))
    return lines
