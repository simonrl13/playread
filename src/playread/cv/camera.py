"""Camera calibration over time without a keypoint model (baseline).

A broadcast main camera pans/tilts/zooms around a fixed point, so any two frames of it are
related by a homography (for every static point, whatever its depth). We
  1. calibrate a few keyframes (court -> image homography, e.g. from hand-picked landmarks),
  2. per frame, match ORB features directly against the keyframes (re-localization; also
     recovers after replays / other cameras) and chain frame-to-frame in between.
Frames that match no keyframe and break the chain are "uncalibrated" (other camera, close-up,
replay) — this doubles as the shot filter for now. Replace with a court-keypoint model
(basketball-court-detection-2) once the dataset is available.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraConfig:
    n_features: int = 3000
    ratio: float = 0.75  # Lowe ratio test
    ransac_px: float = 3.0
    min_inliers_key: int = 60  # direct match to a keyframe
    min_inliers_chain: int = 80  # frame-to-frame
    rematch_every: int = 5  # frames between direct keyframe matches
    max_chain: int = 90  # frames chained without a successful keyframe match
    ignore_boxes: tuple[tuple[int, int, int, int], ...] = ()  # static overlays (x0, y0, x1, y1)


@dataclass
class Keyframe:
    frame: int
    H_court_to_img: np.ndarray
    kp: list = field(default_factory=list)
    des: np.ndarray | None = None


class CameraTracker:
    def __init__(self, cfg: CameraConfig, keyframes: list[tuple[int, np.ndarray, np.ndarray]]):
        """keyframes: (frame index, BGR image, court->image homography)."""
        self.cfg = cfg
        self.orb = cv2.ORB_create(cfg.n_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.keys: list[Keyframe] = []
        for idx, img, H in keyframes:
            kp, des = self._features(img, None)
            self.keys.append(Keyframe(idx, H, kp, des))
        self._prev = None  # (kp, des, H_court_to_img)
        self._chain = 0
        self._i = 0

    def reset(self) -> None:
        """Forget the previous frame (after a cut or a seek); keyframes are kept."""
        self._prev = None
        self._chain = 0
        self._i = 0

    def _mask(self, shape, boxes) -> np.ndarray:
        m = np.full(shape[:2], 255, np.uint8)
        for x0, y0, x1, y1 in self.cfg.ignore_boxes:
            m[y0:y1, x0:x1] = 0
        if boxes is not None:
            for x0, y0, x1, y1 in np.asarray(boxes, int):
                m[max(y0, 0) : y1, max(x0, 0) : x1] = 0  # players move: not camera motion
        return m

    def _features(self, img, boxes):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return self.orb.detectAndCompute(gray, self._mask(img.shape, boxes))

    def _match(self, kp1, des1, kp2, des2) -> tuple[np.ndarray | None, int]:
        """Homography image1 -> image2 and inlier count."""
        if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
            return None, 0
        pairs = self.bf.knnMatch(des1, des2, k=2)
        good = [
            m
            for m, n in (p for p in pairs if len(p) == 2)
            if m.distance < self.cfg.ratio * n.distance
        ]
        if len(good) < 8:
            return None, 0
        a = np.float32([kp1[m.queryIdx].pt for m in good])
        b = np.float32([kp2[m.trainIdx].pt for m in good])
        H, inl = cv2.findHomography(a, b, cv2.RANSAC, self.cfg.ransac_px)
        return (H, int(inl.sum())) if H is not None else (None, 0)

    def update(self, img: np.ndarray, boxes=None) -> tuple[np.ndarray | None, str]:
        """court->image homography for this frame (or None) and how it was obtained:
        'key' (direct keyframe match), 'chain', or 'lost'."""
        kp, des = self._features(img, boxes)
        H_out, how = None, "lost"
        if (
            self._prev is None
            or self._i % self.cfg.rematch_every == 0
            or self._chain > self.cfg.max_chain
        ):
            best = (None, 0, None)
            for k in self.keys:
                Hk, n = self._match(k.kp, k.des, kp, des)
                if n > best[1]:
                    best = (Hk, n, k)
            if best[0] is not None and best[1] >= self.cfg.min_inliers_key:
                H_out, how = best[0] @ best[2].H_court_to_img, "key"
                self._chain = 0
        if H_out is None and self._prev is not None and self._chain <= self.cfg.max_chain:
            Hc, n = self._match(self._prev[0], self._prev[1], kp, des)
            if Hc is not None and n >= self.cfg.min_inliers_chain:
                H_out, how = Hc @ self._prev[2], "chain"
                self._chain += 1
        self._prev = (kp, des, H_out) if H_out is not None else None
        self._i += 1
        return (H_out / H_out[2, 2] if H_out is not None else None), how
