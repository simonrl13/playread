"""Court keypoints -> per-frame homography, in meters.

The public court-keypoint dataset (Roboflow `basketball-court-detection-2`, CC BY 4.0) labels
33 points per frame. Their meaning is not documented in the export; the layout below was read
from the template positions the export gives invisible points (a top-down court drawing) and
checked against the labelled frames (`scripts/check_keypoint_layout.py`, docs/RESULTS.md).

Every index maps to one of our named landmarks (`court.homography.landmarks`), so the same
model output gives a homography on an NBA court (public data) or a FIBA court (NBB): only the
court positions change. Points whose FIBA position differs from the NBA one (3-pt line
joins and top) take the FIBA position under the FIBA spec; rims (off the floor plane) and the
sideline points level with the 3-pt top (no FIBA line there) are left out of the fit.

Homographies here map court meters -> image pixels (as in `court.homography`).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from playread.court.homography import landmarks, project
from playread.court.spec import CourtSpec

# Index -> landmark name. "far" = the sideline away from the main camera (+y), "left" = x < 0.
# `None` = no fixed floor position on every court (see SIDELINE_HASH / RIM below).
ROBOFLOW_COURT_33: tuple[str | None, ...] = (
    "left_corner_far",  # 0
    "left_3pt_base_far",  # 1
    "left_key_base_far",  # 2
    "left_key_base_near",  # 3
    "left_3pt_base_near",  # 4
    "left_corner_near",  # 5
    "left_rim",  # 6  (in the air: not used for the floor homography)
    "left_3pt_join_far",  # 7
    "left_3pt_join_near",  # 8
    "left_ft_far",  # 9
    "left_ft_center",  # 10
    "left_ft_near",  # 11
    "left_sideline_hash_far",  # 12
    "left_3pt_top",  # 13
    "left_sideline_hash_near",  # 14
    "mid_far",  # 15
    "center",  # 16
    "mid_near",  # 17
    "right_sideline_hash_far",  # 18
    "right_3pt_top",  # 19
    "right_sideline_hash_near",  # 20
    "right_ft_far",  # 21
    "right_ft_center",  # 22
    "right_ft_near",  # 23
    "right_3pt_join_far",  # 24
    "right_3pt_join_near",  # 25
    "right_rim",  # 26 (in the air)
    "right_corner_far",  # 27
    "right_3pt_base_far",  # 28
    "right_key_base_far",  # 29
    "right_key_base_near",  # 30
    "right_3pt_base_near",  # 31
    "right_corner_near",  # 32
)

# Points left out of every homography fit. Rims are in the air. Points 12/14/18/20 sit on the
# sidelines level with the 3-pt top; on the labelled (NBA) frames they land ~0.2 m from the
# NBA 28-ft hash marks and FIBA courts have no line there, so they are not a reliable floor
# landmark (docs/RESULTS.md, "Court keypoints: layout check").
NOT_FITTED = frozenset(
    n for n in ROBOFLOW_COURT_33 if n and (n.endswith("_rim") or "sideline_hash" in n)
)


def keypoint_court_positions(
    spec: CourtSpec, names: tuple[str | None, ...] = ROBOFLOW_COURT_33
) -> np.ndarray:
    """(K, 2) court position of each keypoint index in meters; NaN for points that are not
    used in a fit (`NOT_FITTED`, or unknown names)."""
    lm = landmarks(spec)
    out = np.full((len(names), 2), np.nan)
    for i, n in enumerate(names):
        if n is None or n in NOT_FITTED or n not in lm:
            continue
        out[i] = lm[n]
    return out


@dataclass
class FrameHomography:
    """Court -> image homography for one frame. `H` is None when the fit failed."""

    H: np.ndarray | None
    n_points: int  # keypoints used (confident and with a court position)
    n_inliers: int
    rmse_px: float  # reprojection RMSE of the inliers, image pixels


def _well_spread(court_pts: np.ndarray, min_area_m2: float) -> bool:
    """False when the points are (nearly) collinear: the homography is then unconstrained."""
    if len(court_pts) < 4:
        return False
    hull = cv2.convexHull(court_pts.astype(np.float32))
    return float(cv2.contourArea(hull)) >= min_area_m2


def _triangle_area(p: np.ndarray) -> float:
    (ax, ay), (bx, by) = p[1] - p[0], p[2] - p[0]
    return abs(ax * by - ay * bx) / 2


def _in_general_position(court_pts: np.ndarray, min_triangle_m2: float) -> bool:
    """Do 4 of the points form a proper quadrilateral (no 3 of them nearly in line)? Without
    that a homography is undetermined, however small its residual: at mid-court the half-court
    line gives 3 points in line and one more point is not enough."""
    tri = {t: _triangle_area(court_pts[list(t)]) for t in combinations(range(len(court_pts)), 3)}
    return any(
        all(tri[t] >= min_triangle_m2 for t in combinations(q, 3))
        for q in combinations(range(len(court_pts)), 4)
    )


def fit_keypoint_homography(
    kpts: np.ndarray,
    spec: CourtSpec,
    *,
    conf: np.ndarray | None = None,
    min_conf: float = 0.5,
    ransac_px: float = 10.0,
    min_inliers: int = 4,
    min_area_m2: float = 4.0,
    min_triangle_m2: float = 1.0,
    names: tuple[str | None, ...] = ROBOFLOW_COURT_33,
    image_size: tuple[int, int] | None = None,
) -> FrameHomography:
    """Fit a court -> image homography from one frame's keypoints.

    `kpts`: (K, 2) image coords, NaN (or conf < min_conf) = not seen. Points with no court
    position on `spec` are ignored. RANSAC with `ransac_px`; the fit is rejected (H=None) with
    fewer than `min_inliers` inliers or when the inliers span less than `min_area_m2` of
    court (collinear points, e.g. only the baseline), when no 4 inliers are in general position
    (some triangle of them under `min_triangle_m2`), or when the refit misses its own inliers
    by more than `ransac_px`. With `image_size` (width, height), fits
    that are not a possible main-camera view (`plausible_view`, probed at the middle of the
    inlier points: the image center can be off the court) are rejected too."""
    kpts = np.asarray(kpts, float).reshape(-1, 2)
    court = keypoint_court_positions(spec, names)
    ok = np.isfinite(kpts).all(1) & np.isfinite(court).all(1)
    if conf is not None:
        ok &= np.asarray(conf, float).reshape(-1) >= min_conf
    n = int(ok.sum())
    if n < 4 or not _well_spread(court[ok], min_area_m2):
        return FrameHomography(None, n, 0, float("nan"))
    img_pts, court_pts = kpts[ok], court[ok]
    H, mask = cv2.findHomography(court_pts, img_pts, cv2.RANSAC, ransac_px)
    if H is None:
        return FrameHomography(None, n, 0, float("nan"))
    inl = mask.ravel().astype(bool)
    if inl.sum() < min_inliers or not _well_spread(court_pts[inl], min_area_m2):
        return FrameHomography(None, n, int(inl.sum()), float("nan"))
    if not _in_general_position(court_pts[inl], min_triangle_m2):
        return FrameHomography(None, n, int(inl.sum()), float("nan"))
    probe = tuple(np.median(img_pts[inl], axis=0))
    if image_size is not None and not plausible_view(H, image_size, spec, probe_px=probe):
        return FrameHomography(None, n, int(inl.sum()), float("nan"))
    err = np.linalg.norm(project(H, court_pts[inl]) - img_pts[inl], axis=1)
    rmse = float(np.sqrt(np.mean(err**2)))
    if not rmse <= ransac_px:
        return FrameHomography(None, n, int(inl.sum()), rmse)
    return FrameHomography(H, n, int(inl.sum()), rmse)


def plausible_view(
    H: np.ndarray,
    image_size: tuple[int, int],
    spec: CourtSpec,
    margin_m: float = 4.0,
    probe_px: tuple[float, float] | None = None,
) -> bool:
    """Is a court -> image homography a possible main-camera view? The probe pixel (default:
    the image center) must land on the court (within `margin_m`), the court around it must be
    in front of the camera, and the orientation must be the main camera's: +x to the right in
    the image, the far sideline (+y) higher up. A keypoint fit can have a tiny residual and
    still be mirrored or folded (points assigned to the wrong side); this rejects those.

    Pass `probe_px` when the image center may be off the court: a camera framed high (stands
    in the upper half, as in the g1 arena) puts the center 9-16 m beyond the far sideline."""
    w, h = image_size
    probe_px = (w / 2, h / 2) if probe_px is None else probe_px
    try:
        c = image_to_court(H, np.array([probe_px], float))[0]
    except np.linalg.LinAlgError:
        return False
    if not np.isfinite(c).all():
        return False
    if abs(c[0]) > spec.half_length + margin_m or abs(c[1]) > spec.half_width + margin_m:
        return False
    probe = c + np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    hom = np.c_[probe, np.ones(3)] @ np.asarray(H, float).T
    if not (hom[:, 2] * hom[0, 2] > 0).all():  # all on the same side of the horizon
        return False
    img = hom[:, :2] / hom[:, 2:3]
    return bool(img[1, 0] > img[0, 0] and img[2, 1] < img[0, 1])


def image_to_court(H: np.ndarray, img_pts: np.ndarray) -> np.ndarray:
    """Image pixels -> court meters with a court -> image homography."""
    return project(np.linalg.inv(H), img_pts)


def court_error_m(
    H: np.ndarray,
    gt_kpts: np.ndarray,
    spec: CourtSpec,
    names: tuple[str | None, ...] = ROBOFLOW_COURT_33,
) -> np.ndarray:
    """Reprojection error in meters: each labelled keypoint's image position is mapped to the
    court with `H` and compared with where that landmark really is. Returns one error per
    usable labelled point (visible and with a floor position on `spec`)."""
    gt = np.asarray(gt_kpts, float).reshape(-1, 2)
    court = keypoint_court_positions(spec, names)
    ok = np.isfinite(gt).all(1) & np.isfinite(court).all(1)
    if not ok.any():
        return np.empty(0)
    est = image_to_court(H, gt[ok])
    return np.linalg.norm(est - court[ok], axis=1)


def smooth_homographies(
    Hs: list[np.ndarray | None],
    image_size: tuple[int, int],
    segment: np.ndarray | None = None,
    *,
    spec: CourtSpec,
    window: int = 5,
    max_gap: int = 5,
    ref_half_size_m: float = 4.0,
    ref_height: float = 0.75,
) -> list[np.ndarray | None]:
    """Temporal smoothing of per-frame court -> image homographies.

    Each frame has its own 4 court reference points: a square of side 2 * `ref_half_size_m`
    around what the camera looks at (the court position of the image point at half the width
    and `ref_height` of the height; `image_size` = (width, height)), kept inside the court so
    it stays in view during pans and when the camera is framed high. The points are projected
    with the homographies of the centered `window`, the median image positions are taken and H
    is refit from them. Gaps of up to `max_gap` frames are first filled by linear interpolation
    between their two ends. Nothing crosses a `segment` boundary (camera cuts)."""
    n = len(Hs)
    seg = np.zeros(n, int) if segment is None else np.asarray(segment)
    filled = list(Hs)
    known = [i for i in range(n) if Hs[i] is not None]
    refs = {i: _ref_square(Hs[i], image_size, spec, ref_half_size_m, ref_height) for i in known}
    for a, b in zip(known[:-1], known[1:], strict=False):
        if seg[a] != seg[b] or not 0 < b - a - 1 <= max_gap:
            continue
        pa, pb = project(Hs[a], refs[a]), project(Hs[b], refs[a])
        for i in range(a + 1, b):
            w = (i - a) / (b - a)
            filled[i], refs[i] = _h_from_square(refs[a], pa + w * (pb - pa)), refs[a]
    out: list[np.ndarray | None] = [None] * n
    half = window // 2
    for i in range(n):
        if filled[i] is None:
            continue
        near = [
            project(filled[j], refs[i])
            for j in range(max(0, i - half), min(n, i + half + 1))
            if seg[j] == seg[i] and filled[j] is not None
        ]
        out[i] = _h_from_square(refs[i], np.median(near, axis=0))
    return out


def _ref_square(H, image_size, spec: CourtSpec, r: float, height: float) -> np.ndarray:
    look = image_to_court(H, np.array([[image_size[0] / 2, image_size[1] * height]]))[0]
    lim = np.array([spec.half_length - r, spec.half_width - r])
    cx, cy = np.clip(look, -lim, lim)
    return np.array([[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]])


def _h_from_square(ref: np.ndarray, img: np.ndarray) -> np.ndarray:
    return cv2.getPerspectiveTransform(ref.astype(np.float32), img.astype(np.float32))


def court_agreement_m(H_a: np.ndarray, H_b: np.ndarray, img_pts: np.ndarray) -> np.ndarray:
    """Distance in meters between where two court -> image homographies put the same image
    points on the court (e.g. players' feet). Neither is assumed correct."""
    img_pts = np.asarray(img_pts, float).reshape(-1, 2)
    if len(img_pts) == 0:
        return np.empty(0)
    return np.linalg.norm(image_to_court(H_a, img_pts) - image_to_court(H_b, img_pts), axis=1)
