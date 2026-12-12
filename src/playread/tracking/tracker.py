"""Player tracking baseline: SORT-style IoU tracker (constant-velocity boxes, Hungarian
matching, lost-track buffer). Dependency-free (scipy). supervision 0.33 dropped ByteTrack;
swap in ByteTrack/BoT-SORT (Roboflow `trackers`, Apache-2.0) if ID switches demand it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import supervision as sv
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class TrackerConfig:
    track_activation_threshold: float = 0.3  # min detection confidence to start a track
    lost_track_buffer: int = 30  # frames a lost track is kept (predicted forward)
    minimum_matching_threshold: float = 0.3  # min IoU to match a detection to a track
    minimum_consecutive_frames: int = 2  # hits before a track id is reported


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


@dataclass
class _Track:
    tid: int
    box: np.ndarray
    vel: np.ndarray
    hits: int = 1
    lost: int = 0


class PlayerTracker:
    def __init__(self, cfg: TrackerConfig, frame_rate: int = 30):
        self.cfg = cfg
        self.frame_rate = frame_rate
        self._tracks: list[_Track] = []
        self._next = 1

    def reset(self) -> None:
        """Call at camera cuts: identities do not survive a cut."""
        self._tracks = []

    def update(self, det: sv.Detections) -> sv.Detections:
        """Detections with tracker_id set (only confirmed tracks are returned)."""
        for t in self._tracks:  # predict
            t.box = t.box + t.vel
        boxes = det.xyxy if len(det) else np.empty((0, 4))
        pred = np.array([t.box for t in self._tracks]).reshape(-1, 4)
        iou = iou_matrix(pred, boxes)
        matched_t, matched_d = set(), {}
        if iou.size:
            r, c = linear_sum_assignment(-iou)
            for i, j in zip(r, c, strict=True):
                if iou[i, j] >= self.cfg.minimum_matching_threshold:
                    matched_t.add(i)
                    matched_d[j] = i
        for j, i in matched_d.items():
            t = self._tracks[i]
            t.vel = 0.5 * t.vel + 0.5 * (boxes[j] - (t.box - t.vel))
            t.box, t.hits, t.lost = boxes[j].copy(), t.hits + 1, 0
        for i, t in enumerate(self._tracks):
            if i not in matched_t:
                t.lost += 1
        conf = det.confidence if len(det) and det.confidence is not None else np.ones(len(boxes))
        for j in range(len(boxes)):
            if j not in matched_d and conf[j] >= self.cfg.track_activation_threshold:
                self._tracks.append(_Track(self._next, boxes[j].copy(), np.zeros(4)))
                matched_d[j] = len(self._tracks) - 1
                self._next += 1
        ids = np.full(len(boxes), -1)
        for j, i in matched_d.items():
            t = self._tracks[i]
            if t.hits >= self.cfg.minimum_consecutive_frames:
                ids[j] = t.tid
        self._tracks = [t for t in self._tracks if t.lost <= self.cfg.lost_track_buffer]
        out = det[ids >= 0] if len(det) else det
        out.tracker_id = ids[ids >= 0].astype(int) if len(det) else np.array([], int)
        return out
