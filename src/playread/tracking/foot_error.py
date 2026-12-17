"""Where does the pipeline put a player, and where are their feet?

Reference for one player in a hand-labelled frame: the midpoint of the two ankles from a
body-pose model, lowered to the floor, mapped with the homography of the hand-labelled court
points. The error splits into two parts that can be measured separately:

- court: the same image point mapped with the pipeline's and with the hand-labelled court
- foot point: box bottom-center (what the pipeline uses) vs the ankles, both on the
  hand-labelled court
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from playread.court.keypoints import image_to_court
from playread.court.spec import CourtSpec
from playread.tracking.project import feet_points, on_court
from playread.tracking.tracker import iou_matrix


@dataclass(frozen=True)
class FootErrorConfig:
    min_iou: float = 0.5
    min_ankle_conf: float = 0.5
    ankle_height: float = 0.066
    ankle_height_range: tuple[float, float] = (0.055, 0.08)
    foot_raise: float = 0.055
    court_margin: float = 0.5


def floor_point(ankles: np.ndarray, boxes: np.ndarray, ankle_height: float) -> np.ndarray:
    """(N, 2, 2) ankle pixels -> (N, 2) point on the floor between the feet."""
    p = np.asarray(ankles, float).mean(axis=1)
    p[:, 1] += ankle_height * (boxes[:, 3] - boxes[:, 1])
    return p


def match_poses(boxes, pose_boxes, ankle_conf, cfg: FootErrorConfig) -> np.ndarray:
    """Pose index per player box (-1: no clear match, or an ankle is not seen). A pose that is
    the best match of two boxes is given to neither."""
    if len(boxes) == 0 or len(pose_boxes) == 0:
        return np.full(len(boxes), -1)
    iou = iou_matrix(np.asarray(boxes, float), np.asarray(pose_boxes, float))
    best = iou.argmax(axis=1)
    ok = iou[np.arange(len(boxes)), best] >= cfg.min_iou
    ok &= (ankle_conf[best] >= cfg.min_ankle_conf).all(axis=1)
    best = np.where(ok, best, -1)
    shared = [b for b in np.unique(best[best >= 0]) if (best == b).sum() > 1]
    best[np.isin(best, shared)] = -1
    return best


def frame_foot_errors(
    boxes: np.ndarray,
    poses: tuple[np.ndarray, np.ndarray, np.ndarray],
    H_pipeline: np.ndarray,
    H_hand: np.ndarray,
    spec: CourtSpec,
    cfg: FootErrorConfig,
    ankle_height: float | None = None,
    foot_raise: float = 0.0,
) -> pd.DataFrame:
    """One row per player on the court (by the hand-labelled court): `matched`, reference x, y,
    pipeline offset `dx`, `dy`, and `total`, `court`, `foot` errors in meters. `foot_raise`
    tries a foot point that much (share of box height) above the box bottom."""
    h = cfg.ankle_height if ankle_height is None else ankle_height
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    feet = feet_points(boxes)
    keep = on_court(image_to_court(H_hand, feet), spec, cfg.court_margin)
    boxes = boxes[keep]
    feet = feet_points(boxes, foot_raise)
    on_hand = image_to_court(H_hand, feet)
    pipe = image_to_court(H_pipeline, feet)
    pose_boxes, ankles, conf = poses
    m = match_poses(boxes, pose_boxes, conf, cfg)
    ref = np.full((len(boxes), 2), np.nan)
    if (m >= 0).any():
        px = floor_point(ankles[m[m >= 0]], boxes[m >= 0], h)
        ref[m >= 0] = image_to_court(H_hand, px)
    return pd.DataFrame(
        {
            "matched": m >= 0,
            "ref_x": ref[:, 0],
            "ref_y": ref[:, 1],
            "dx": pipe[:, 0] - ref[:, 0],
            "dy": pipe[:, 1] - ref[:, 1],
            "total": np.linalg.norm(pipe - ref, axis=1),
            "court": np.linalg.norm(pipe - on_hand, axis=1),
            "foot": np.linalg.norm(on_hand - ref, axis=1),
        }
    )


def summarize(rows: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Median / p90 per error part; the median's 95% interval resamples frames, because
    players in one frame share its court error. `rows` needs a `frame` column."""
    rng = np.random.default_rng(seed)
    m = rows[rows["matched"]]
    if m.empty:
        raise ValueError("no player was matched to a pose")
    out = {
        "frames": int(rows["frame"].nunique()),
        "players_on_court": len(rows),
        "players_measured": len(m),
        "bias_dx_m": float(m["dx"].median()),
        "bias_dy_m": float(m["dy"].median()),
    }
    for part, src in (("total", m), ("foot", m), ("court", rows)):
        by = [g[part].to_numpy() for _, g in src.groupby("frame")]
        boot = [
            np.median(np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]))
            for _ in range(n_boot)
        ]
        out[part] = {
            "median_m": float(src[part].median()),
            "ci95_m": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
            "p90_m": float(src[part].quantile(0.9)),
            "share_under_0_5m": float((src[part] < 0.5).mean()),
            "share_under_1m": float((src[part] < 1.0).mean()),
        }
    return out
