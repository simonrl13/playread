"""Pre-labels for human correction: court keypoints projected through a homography, detector
boxes, and frame selection spread over time and camera views."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import supervision as sv

from playread.court.homography import landmarks, project
from playread.court.spec import CourtSpec
from playread.cv.cvat import keypoint_names


def keypoint_prelabels(
    H: np.ndarray,
    spec: CourtSpec,
    shape: tuple[int, int],
    ignore_boxes=(),
    margin_px: float = 2.0,
) -> dict[str, list]:
    """Court landmarks projected into the image: {name: [u, v, visible]}.

    A point is visible if it lands inside the image (not under a broadcast overlay) and in
    front of the camera. Hidden points keep their projected position, so they can be moved
    in if they are actually visible."""
    h, w = shape[:2]
    lm = landmarks(spec)
    names = keypoint_names(spec)
    court = np.array([lm[n] for n in names], float)
    hom = np.c_[court, np.ones(len(court))] @ H.T
    uv = project(H, court)
    out = {}
    for n, (u, v), z in zip(names, uv, hom[:, 2], strict=True):
        vis = bool(z > 0 and margin_px <= u < w - margin_px and margin_px <= v < h - margin_px)
        for x0, y0, x1, y1 in ignore_boxes:
            if x0 <= u < x1 and y0 <= v < y1:
                vis = False
        if not (np.isfinite(u) and np.isfinite(v)):
            u, v, vis = 0.0, 0.0, False
        u, v = np.clip(u, 0, w - 1), np.clip(v, 0, h - 1)  # CVAT needs points in the image
        out[n] = [round(float(u), 1), round(float(v), 1), int(vis)]
    return out


def boxes_from_detections(det: sv.Detections) -> list[dict]:
    return [
        {"cls": str(c), "xyxy": [round(float(v), 1) for v in b], "conf": round(float(p), 3)}
        for b, c, p in zip(det.xyxy, det.data["class_name"], det.confidence, strict=True)
    ]


def view_of(H: np.ndarray, shape: tuple[int, int]) -> tuple[float, float]:
    """(court x under the image center, image width in court meters at that point):
    where the camera looks and how zoomed in it is."""
    h, w = shape[:2]
    Hi = np.linalg.inv(H)
    pts = project(Hi, np.array([[w / 2, h / 2], [0, h / 2], [w - 1, h / 2]], float))
    return float(pts[0, 0]), float(np.linalg.norm(pts[2] - pts[1]))


@dataclass
class Candidate:
    t: float
    frame: int
    stratum: str
    score: float = 0.0


def select_spread(cands: list[Candidate], n: int, min_gap_s: float) -> list[Candidate]:
    """Pick n candidates round-robin over strata, each time taking the candidate farthest
    (in time) from those already picked and at least `min_gap_s` away; higher `score`
    breaks ties. Deterministic."""
    by: dict[str, list[Candidate]] = {}
    for c in cands:
        by.setdefault(c.stratum, []).append(c)
    picked: list[Candidate] = []
    strata = sorted(by)
    while len(picked) < n and strata:
        progressed = False
        for s in list(strata):
            if len(picked) >= n:
                break
            pool = [c for c in by[s] if all(abs(c.t - p.t) >= min_gap_s for p in picked)]
            if not pool:
                strata.remove(s)
                continue
            far = lambda c: (min((abs(c.t - p.t) for p in picked), default=1e9), c.score)  # noqa: E731
            best = max(pool, key=far)
            picked.append(best)
            by[s].remove(best)
            progressed = True
        if not progressed:
            break
    return sorted(picked, key=lambda c: c.t)
