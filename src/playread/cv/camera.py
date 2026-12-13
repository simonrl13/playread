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

from dataclasses import dataclass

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
    # frame-to-frame chaining: "orb" (feature matching, slow) or "lk" (optical flow on
    # corners, ~10x cheaper; keyframe matching still corrects drift every rematch_every)
    chain_method: str = "orb"
    orb_scale: float = 1.0  # run ORB on a downscaled image (0.5 = 4x fewer pixels)
    lk_corners: int = 400
    lk_min_inliers: int = 60


@dataclass
class Keyframe:
    frame: int
    H_court_to_img: np.ndarray
    kp: np.ndarray | None = None  # (N, 2) keypoint coordinates
    des: np.ndarray | None = None


def lk_motion(
    prev_gray: np.ndarray, prev_mask: np.ndarray | None, gray: np.ndarray, corners: int, ransac_px
) -> tuple[np.ndarray | None, int]:
    """Image homography previous frame -> this frame from LK optical flow on corners (corners
    are taken outside `prev_mask`'s zeros: players and overlays), and its RANSAC inlier count."""
    pts = cv2.goodFeaturesToTrack(prev_gray, corners, 0.01, 8, mask=prev_mask)
    if pts is None or len(pts) < 8:
        return None, 0
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    if ok.sum() < 8:
        return None, 0
    H, inl = cv2.findHomography(pts[ok], nxt[ok], cv2.RANSAC, ransac_px)
    return (H, int(inl.sum())) if H is not None else (None, 0)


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
        self._prev_lk = None  # (gray, mask, H_court_to_img or None)
        self.last_motion = None  # image homography previous -> current frame (lk mode)
        self._last_key: Keyframe | None = None
        self._chain = 0
        self._i = 0

    def reset(self) -> None:
        """Forget the previous frame (after a cut or a seek); keyframes are kept."""
        self._prev = None
        self._prev_lk = None
        self.last_motion = None
        self._last_key = None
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
        """ORB keypoint coordinates (full-resolution pixels, (N, 2)) and descriptors."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = self._mask(img.shape, boxes)
        sc = self.cfg.orb_scale
        if sc != 1.0:
            gray = cv2.resize(gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        kp, des = self.orb.detectAndCompute(gray, mask)
        pts = np.float32([k.pt for k in kp]).reshape(-1, 2) / sc
        return pts, des

    def _match(self, kp1, des1, kp2, des2) -> tuple[np.ndarray | None, int]:
        """Homography image1 -> image2 and inlier count."""
        if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:  # kp = (N, 2) points
            return None, 0
        pairs = self.bf.knnMatch(des1, des2, k=2)
        good = [
            m
            for m, n in (p for p in pairs if len(p) == 2)
            if m.distance < self.cfg.ratio * n.distance
        ]
        if len(good) < 8:
            return None, 0
        a = kp1[[m.queryIdx for m in good]]
        b = kp2[[m.trainIdx for m in good]]
        H, inl = cv2.findHomography(a, b, cv2.RANSAC, self.cfg.ransac_px)
        return (H, int(inl.sum())) if H is not None else (None, 0)

    def _chain_lk(self, gray, mask) -> tuple[np.ndarray | None, int]:
        """Homography previous frame -> this frame from LK optical flow on corners."""
        pg, pm, _ = self._prev_lk
        return lk_motion(pg, pm, gray, self.cfg.lk_corners, self.cfg.ransac_px)

    def update(self, img: np.ndarray, boxes=None) -> tuple[np.ndarray | None, str]:
        """court->image homography for this frame (or None) and how it was obtained:
        'key' (direct keyframe match), 'chain', or 'lost'."""
        lk = self.cfg.chain_method == "lk"
        prev = self._prev_lk if lk else self._prev
        has_prev = prev is not None and prev[2] is not None  # previous frame was calibrated
        H_out, how = None, "lost"
        rematch = (
            not has_prev
            or self._i % self.cfg.rematch_every == 0
            or self._chain > self.cfg.max_chain
        )
        kp = des = None
        if rematch or not lk:
            kp, des = self._features(img, boxes)
        if rematch:
            best = (None, 0, None)
            # while tracking well, re-check only the keyframe that matched last; search all
            # keyframes when lost or now and then (the camera may have panned to another one)
            full = (
                not has_prev
                or self._last_key is None
                or self._i % (6 * self.cfg.rematch_every) == 0
            )
            for k in self.keys if full else [self._last_key]:
                Hk, n = self._match(k.kp, k.des, kp, des)
                if n > best[1]:
                    best = (Hk, n, k)
            if best[0] is not None and best[1] >= self.cfg.min_inliers_key:
                H_out, how = best[0] @ best[2].H_court_to_img, "key"
                self._last_key = best[2]
                self._chain = 0
        gray = mask = None
        self.last_motion = None
        if lk:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            mask = self._mask(img.shape, boxes)
            if self._prev_lk is not None:  # frame-to-frame image motion, also when lost
                Hm, nm = self._chain_lk(gray, mask)
                if Hm is not None and nm >= self.cfg.lk_min_inliers:
                    self.last_motion = Hm / Hm[2, 2]
        if H_out is None and has_prev and self._chain <= self.cfg.max_chain:
            if lk:
                Hc = self.last_motion
                ok, H_prev = Hc is not None, self._prev_lk[2]
            else:
                Hc, n = self._match(self._prev[0], self._prev[1], kp, des)
                ok, H_prev = n >= self.cfg.min_inliers_chain, self._prev[2]
            if Hc is not None and ok:
                H_out, how = Hc @ H_prev, "chain"
                self._chain += 1
        if H_out is not None:
            H_out = H_out / H_out[2, 2]
        if lk:
            self._prev_lk = (gray, mask, H_out)
        else:
            self._prev = (kp, des, H_out) if H_out is not None else None
        self._i += 1
        return H_out, how
