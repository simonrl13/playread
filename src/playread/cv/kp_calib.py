"""Per-frame court calibration from the court-keypoint model, replacing the camera tracker's.

The camera tracker (cv/camera.py) chains homographies from a few hand-calibrated keyframes;
when a view has no keyframe (g2's right half) it can only reach it by chaining. Here every
processed frame gets its own homography from the keypoint model, smoothed within camera
segments (cuts from the cached `cut` score), and the cached detections are re-projected.

No model import: keypoints come in as arrays, so this is unit-tested without a GPU.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from playread.court.keypoints import fit_keypoint_homography, smooth_homographies
from playread.court.spec import CourtSpec
from playread.tracking.project import feet_points, to_court


def cut_segments(cut: np.ndarray, threshold: float) -> np.ndarray:
    """Segment id per frame: a new segment starts at every frame whose cut score is above
    `threshold` (and at the first frame)."""
    c = np.asarray(cut, float) > threshold
    if len(c):
        c[0] = True
    return np.cumsum(c) - 1


def keypoint_calibration(
    frames: pd.DataFrame,
    kpts: list[np.ndarray],
    confs: list[np.ndarray],
    spec: CourtSpec,
    image_size: tuple[int, int],
    *,
    cut_threshold: float = 0.5,
    min_conf: float = 0.5,
    smooth_window: int = 5,
    max_gap: int = 3,
    fallback: pd.Series | None = None,
) -> pd.DataFrame:
    """frames (frame, t, cut, ...) + one (K, 2) keypoint array and (K,) confidences per row ->
    a copy with `H` (flat 9-list or None) and `how` = "kp" | "kp_interp" | "lost" (or
    "camera" where `fallback`, the camera tracker's flat H per row, is used because the
    keypoint fit failed)."""
    if not (len(frames) == len(kpts) == len(confs)):
        raise ValueError("one keypoint array per frame")
    raw = [
        fit_keypoint_homography(k, spec, conf=c, min_conf=min_conf, image_size=image_size).H
        for k, c in zip(kpts, confs, strict=True)
    ]
    seg = cut_segments(frames["cut"].to_numpy(float), cut_threshold)
    sm = smooth_homographies(raw, image_size, seg, spec=spec, window=smooth_window, max_gap=max_gap)
    out = frames.copy()
    H_col, how = [], []
    fb = None if fallback is None else list(fallback)
    for i, (r, s) in enumerate(zip(raw, sm, strict=True)):
        if s is not None:
            H_col.append((s / s[2, 2]).ravel().tolist())
            how.append("kp" if r is not None else "kp_interp")
        elif fb is not None and fb[i] is not None:
            H_col.append(list(np.asarray(fb[i], float).ravel()))
            how.append("camera")
        else:
            H_col.append(None)
            how.append("lost")
    out["H"] = H_col
    out["how"] = how
    return out


def reproject_dets(
    dets: pd.DataFrame, frames: pd.DataFrame, foot_raise: float = 0.0
) -> pd.DataFrame:
    """Recompute court x, y of the cached people detections (`feet_points` of the box) with
    each frame's `H` (court -> image, flat); NaN where the frame has none. Balls stay NaN."""
    out = dets.copy()
    out["x"], out["y"] = np.nan, np.nan
    H_of = {f: h for f, h in zip(frames["frame"], frames["H"], strict=True) if h is not None}
    people = out["cls"] != "ball"
    for f, idx in out[people].groupby("frame").groups.items():
        h = H_of.get(f)
        if h is None:
            continue
        H = np.asarray(h, float).reshape(3, 3)
        boxes = out.loc[idx, ["x0", "y0", "x1", "y1"]].to_numpy(float)
        xy = to_court(H, feet_points(boxes, foot_raise))
        out.loc[idx, "x"] = xy[:, 0]
        out.loc[idx, "y"] = xy[:, 1]
    return out
