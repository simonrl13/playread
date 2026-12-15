"""Court-keypoint labelling round: pick frames for a blank CVAT task, then turn the labelled
skeletons into a YOLO pose dataset in the 33-point layout of the court-keypoint model.

Frames are picked without any homography fit (camera tracking or keypoint model), so the set
is not biased toward views the current models already map well; they only have to lie in a
game-view camera segment of the run (not a replay, insert or close-up).

Labels are checked by fitting one homography per frame to all labelled points: a point far
off that fit, or a fit that is not a possible main-camera view (left/right or far/near
swapped), is flagged for review.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from playread.court.homography import landmarks, project
from playread.court.keypoints import ROBOFLOW_COURT_33, plausible_view
from playread.court.spec import CourtSpec

# YOLO pose visibility: 0 = not labelled, 1 = labelled but hidden, 2 = visible.
NOT_LABELLED, OCCLUDED, VISIBLE = 0, 1, 2


def free_of_cuts(t: np.ndarray, cut: np.ndarray, threshold: float, margin_s: float) -> np.ndarray:
    """Mask of frames at least `margin_s` from any camera cut (cut score > threshold)."""
    t = np.asarray(t, float)
    cuts = t[np.asarray(cut, float) > threshold]
    if len(cuts) == 0:
        return np.ones(len(t), bool)
    cuts = np.sort(cuts)
    i = np.searchsorted(cuts, t)
    before = np.abs(t - cuts[np.clip(i - 1, 0, len(cuts) - 1)])
    after = np.abs(cuts[np.clip(i, 0, len(cuts) - 1)] - t)
    return np.minimum(before, after) >= margin_s


def in_game_segments(frame: np.ndarray, segments: pd.DataFrame) -> np.ndarray:
    """Mask of frames inside a camera segment of the run that is not flagged as a replay
    (`segments.csv`: start_frame, end_frame, replay). Frames outside every segment (camera
    lost, close-ups) and replay / other-game inserts (wrong scoreboard) are left out."""
    frame = np.asarray(frame)
    ok = np.zeros(len(frame), bool)
    for r in segments[~segments["replay"].astype(bool)].itertuples():
        ok |= (frame >= r.start_frame) & (frame <= r.end_frame)
    return ok


def spread_pick(
    t: np.ndarray,
    n: int,
    min_gap_s: float,
    taken_t: np.ndarray | None = None,
    exclude_gap_s: float = 0.0,
    accept: Callable[[int], bool] | None = None,
) -> list[int]:
    """Indices of up to `n` candidates spread evenly over their order (one target per
    1/n-th of the candidates), each at least `min_gap_s` from the others and `exclude_gap_s`
    from `taken_t` (frames already in another task). `accept(i)` is asked lazily, nearest
    candidate first; a rejected candidate is never asked again."""
    t = np.asarray(t, float)
    ok = np.ones(len(t), bool)
    for tt in np.asarray(taken_t if taken_t is not None else [], float):
        ok &= np.abs(t - tt) >= exclude_gap_s
    chosen: list[int] = []
    if n <= 0 or len(t) == 0:
        return chosen
    for q in np.linspace(0, len(t) - 1, n).round().astype(int):
        while True:
            free = np.flatnonzero(ok)
            if len(free) == 0:
                return sorted(chosen)
            k = int(free[np.argmin(np.abs(free - q))])
            ok[k] = False
            if accept is None or accept(k):
                break
        chosen.append(k)
        ok &= np.abs(t - t[k]) >= min_gap_s
    return sorted(chosen)


def split_of(t: float, block_s: float, val_every: int) -> str:
    """'val' for every `val_every`-th block of `block_s` seconds of video, else 'train':
    train and val frames are then minutes apart, never neighbours of one play."""
    return "val" if int(t // block_s) % val_every == val_every - 1 else "train"


def to_model_layout(points: dict[str, tuple[float, float, int]]) -> np.ndarray:
    """FIBA-named points {name: (u, v, vis)} in pixels -> (33, 3) array in the model's
    layout (`ROBOFLOW_COURT_33`). Points the model has no slot for (center circle, FT circle
    top) are dropped; model points nobody labels (rims, sideline hashes) get vis 0, which
    YOLO pose training ignores."""
    out = np.zeros((len(ROBOFLOW_COURT_33), 3))
    for i, name in enumerate(ROBOFLOW_COURT_33):
        if name in points and points[name][2] > NOT_LABELLED:
            out[i] = points[name]
    return out


@dataclass(frozen=True)
class LabelQA:
    n_points: int
    rmse_px: float  # least-squares fit over all labelled points
    max_px: float
    worst: str | None  # point with the largest residual
    outliers: tuple[str, ...]  # points off the RANSAC fit by more than the threshold
    plausible: bool  # the fit is a possible main-camera view
    H: np.ndarray | None  # court (m) -> image (px), RANSAC inliers
    on_border: tuple[str, ...] = ()  # points on (or past) the image edge: clamped while dragging?

    @property
    def ok(self) -> bool:
        return self.H is not None and self.plausible and not self.outliers and not self.on_border


def label_qa(
    points: dict[str, tuple[float, float, int]],
    spec: CourtSpec,
    image_size: tuple[int, int],
    residual_px: float = 8.0,
    min_points: int = 4,
    border_px: float = 3.0,
) -> LabelQA:
    """Fit one homography to every labelled point of a frame and report how well they agree.
    Needs `min_points` points that are not all on one line. Points within `border_px` of the
    image edge are listed in `on_border`: a point dragged past the edge stays on it, so a
    point that really lies outside the picture looks like a labelled one. The view check
    probes at the median labelled point, which is on the court whatever the framing."""
    lm = landmarks(spec)
    names = [n for n, p in points.items() if p[2] > NOT_LABELLED and n in lm]
    if len(names) < min_points:
        return LabelQA(len(names), np.nan, np.nan, None, (), False, None)
    img = np.array([points[n][:2] for n in names], float)
    court = np.array([lm[n] for n in names], float)
    H_all, _ = cv2.findHomography(court, img, 0)
    H, mask = cv2.findHomography(court, img, cv2.RANSAC, residual_px)
    if H_all is None or H is None:
        return LabelQA(len(names), np.nan, np.nan, None, (), False, None)
    res = np.linalg.norm(project(H_all, court) - img, axis=1)
    off = np.linalg.norm(project(H, court) - img, axis=1) > residual_px
    w, h = image_size
    edge = np.minimum.reduce([img[:, 0], img[:, 1], w - 1 - img[:, 0], h - 1 - img[:, 1]])
    return LabelQA(
        n_points=len(names),
        rmse_px=float(np.sqrt(np.mean(res**2))),
        max_px=float(res.max()),
        worst=names[int(res.argmax())],
        outliers=tuple(n for n, o in zip(names, off, strict=True) if o),
        plausible=plausible_view(H, image_size, spec, probe_px=tuple(np.median(img, axis=0))),
        H=H,
        on_border=tuple(n for n, e in zip(names, edge, strict=True) if e < border_px),
    )


def court_bbox(
    H: np.ndarray, spec: CourtSpec, image_size: tuple[int, int], step_m: float = 0.25
) -> tuple[float, float, float, float] | None:
    """Image box (x0, y0, x1, y1) of the court floor visible in the frame, as in the public
    dataset (the box covers the visible court, not just the labelled points)."""
    w, h = image_size
    xs = np.arange(-spec.half_length, spec.half_length + 1e-9, step_m)
    ys = np.arange(-spec.half_width, spec.half_width + 1e-9, step_m)
    g = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    hom = np.c_[g, np.ones(len(g))] @ np.asarray(H, float).T
    front = hom[:, 2] > 1e-9 if np.median(hom[:, 2]) > 0 else hom[:, 2] < -1e-9
    p = hom[front, :2] / hom[front, 2:3]
    p = p[(p[:, 0] >= 0) & (p[:, 0] <= w) & (p[:, 1] >= 0) & (p[:, 1] <= h)]
    if len(p) == 0:
        return None
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    return float(x0), float(y0), float(x1), float(y1)


def keypoint_bbox(kpts: np.ndarray, image_size: tuple[int, int]) -> tuple[float, ...] | None:
    """Fallback box: extent of the labelled points, clipped to the image."""
    w, h = image_size
    k = kpts[kpts[:, 2] > NOT_LABELLED, :2]
    if len(k) == 0:
        return None
    x0, y0 = np.clip(k.min(0), 0, [w, h])
    x1, y1 = np.clip(k.max(0), 0, [w, h])
    return float(x0), float(y0), float(x1), float(y1)


def yolo_pose_line(
    kpts: np.ndarray, box: tuple[float, float, float, float], image_size: tuple[int, int]
) -> str:
    """One YOLO pose label line (class 0 = court), coordinates normalised to the image.
    Points that are not labelled are written as `0 0 0` (visibility 0: no loss on them)."""
    w, h = image_size
    x0, y0, x1, y1 = box
    parts = [0, (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]
    for u, v, vis in kpts:
        parts += [u / w, v / h, int(vis)] if vis > NOT_LABELLED else [0.0, 0.0, 0]
    return " ".join(str(p) if isinstance(p, int) else f"{p:.6f}" for p in parts)
