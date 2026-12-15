"""Court keypoint evaluation: keypoint accuracy and the homography's error in meters.

Inputs are plain arrays (no model import), so this is unit-tested without a GPU.
Per frame: predicted keypoints (K, 2) + confidences (K,), and labelled keypoints (K, 2) with
NaN where a point is not labelled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from playread.court.keypoints import (
    court_error_m,
    fit_keypoint_homography,
    keypoint_court_positions,
)
from playread.court.spec import CourtSpec


@dataclass
class FrameKeypointResult:
    n_gt: int  # labelled points with a court position
    n_pred: int  # predicted points with conf >= min_conf and a court position
    n_tp_vis: int  # labelled and predicted
    dist_px: np.ndarray  # pixel distance for labelled & predicted points
    fit_ok: bool  # homography from the predictions
    err_m: np.ndarray  # court error of the labelled points under the predicted H
    gt_fit_ok: bool  # homography from the labels themselves (noise floor)
    gt_err_m: np.ndarray


def evaluate_frame(
    pred: np.ndarray,
    conf: np.ndarray,
    gt: np.ndarray,
    spec: CourtSpec,
    *,
    min_conf: float = 0.5,
    ransac_px: float = 10.0,
) -> FrameKeypointResult:
    pred = np.asarray(pred, float).reshape(-1, 2)
    conf = np.asarray(conf, float).reshape(-1)
    gt = np.asarray(gt, float).reshape(-1, 2)
    usable = np.isfinite(keypoint_court_positions(spec)).all(1)
    is_gt = np.isfinite(gt).all(1) & usable
    is_pred = np.isfinite(pred).all(1) & (conf >= min_conf) & usable
    both = is_gt & is_pred
    dist = np.linalg.norm(pred[both] - gt[both], axis=1)
    fh = fit_keypoint_homography(pred, spec, conf=conf, min_conf=min_conf, ransac_px=ransac_px)
    gh = fit_keypoint_homography(gt, spec, ransac_px=ransac_px)
    gt_only = np.where(is_gt[:, None], gt, np.nan)
    err = court_error_m(fh.H, gt_only, spec) if fh.H is not None else np.empty(0)
    gerr = court_error_m(gh.H, gt_only, spec) if gh.H is not None else np.empty(0)
    return FrameKeypointResult(
        n_gt=int(is_gt.sum()),
        n_pred=int(is_pred.sum()),
        n_tp_vis=int(both.sum()),
        dist_px=dist,
        fit_ok=fh.H is not None,
        err_m=err,
        gt_fit_ok=gh.H is not None,
        gt_err_m=gerr,
    )


def summarize(results: list[FrameKeypointResult], pck_px: tuple[float, ...] = (5, 10)) -> dict:
    """Aggregate over frames. Court error: per-frame median over the labelled points, then
    median / mean / p90 over the frames where the label-based homography exists (frames whose
    labels can't define a court are not counted). Frames where the predicted fit fails count
    as failures, not as errors."""
    n_gt = sum(r.n_gt for r in results)
    n_pred = sum(r.n_pred for r in results)
    n_tp = sum(r.n_tp_vis for r in results)
    d = np.concatenate([r.dist_px for r in results]) if results else np.empty(0)
    evaluable = [r for r in results if r.gt_fit_ok]
    fitted = [r for r in evaluable if r.fit_ok and len(r.err_m)]
    per_frame = np.array([np.median(r.err_m) for r in fitted])
    floor = np.array([np.median(r.gt_err_m) for r in evaluable if len(r.gt_err_m)])
    out = {
        "frames": len(results),
        "frames_evaluable": len(evaluable),
        "fit_rate": len(fitted) / len(evaluable) if evaluable else float("nan"),
        "vis_precision": n_tp / n_pred if n_pred else float("nan"),
        "vis_recall": n_tp / n_gt if n_gt else float("nan"),
        "median_px": float(np.median(d)) if len(d) else float("nan"),
        "err_m_median": float(np.median(per_frame)) if len(per_frame) else float("nan"),
        "err_m_mean": float(np.mean(per_frame)) if len(per_frame) else float("nan"),
        "err_m_p90": float(np.quantile(per_frame, 0.9)) if len(per_frame) else float("nan"),
        "frames_err_lt_0_5m": float(np.mean(per_frame < 0.5)) if len(per_frame) else float("nan"),
        "floor_err_m_median": float(np.median(floor)) if len(floor) else float("nan"),
    }
    for t in pck_px:
        # PCK over all labelled points: a missed point counts as wrong
        out[f"pck_{t:g}px"] = float((d <= t).sum() / n_gt) if n_gt else float("nan")
    return out
