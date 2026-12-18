"""Detector interface. THE ONLY MODULE THAT MAY IMPORT ultralytics (AGPL-3.0, see CLAUDE.md).

Everything else depends on the `Detector` / `KeypointDetector` protocols and gets
`supervision` objects back, so the backend can be swapped for a permissive one (e.g. RF-DETR,
Apache-2.0) by adding a class here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import supervision as sv

# ultralytics pip-installs missing packages at runtime by default; dependencies must go
# through pyproject/uv.lock instead (SECURITY.md).
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

# Class names used across cv/ and tracking/; backends map their own labels onto these.
PLAYER, BALL, RIM, REFEREE = "player", "ball", "rim", "referee"
COCO_MAP = {0: PLAYER, 32: BALL}  # COCO person / sports ball (no referee, rim classes)


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> sv.Detections:
        """BGR frame -> detections with data["class_name"] in {player, ball, rim, referee}."""
        ...


class KeypointDetector(Protocol):
    def detect_keypoints(self, frame: np.ndarray) -> sv.KeyPoints: ...


@dataclass
class UltralyticsDetector:
    """YOLO (YOLO26 / YOLO11) detection weights. `class_map` maps model class ids to our
    names; classes not in the map are dropped. Per-class confidence thresholds."""

    weights: str | Path
    class_map: dict[int, str] = field(default_factory=lambda: dict(COCO_MAP))
    conf: dict[str, float] = field(default_factory=lambda: {PLAYER: 0.3, BALL: 0.15})
    imgsz: int = 1280
    device: str | None = None

    def __post_init__(self):
        from ultralytics import YOLO  # noqa: PLC0415 — keep the AGPL import local to this file

        self._model = YOLO(str(self.weights))

    def detect(self, frame: np.ndarray) -> sv.Detections:
        min_conf = min(self.conf.values()) if self.conf else 0.25
        res = self._model.predict(
            frame,
            imgsz=self.imgsz,
            conf=min_conf,
            classes=sorted(self.class_map),
            device=self.device,
            verbose=False,
        )[0]
        det = sv.Detections.from_ultralytics(res)
        if len(det) == 0:
            det.data["class_name"] = np.array([], dtype=object)
            return det
        names = np.array([self.class_map.get(int(c), "") for c in det.class_id], dtype=object)
        thr = np.array([self.conf.get(n, 1.1) for n in names])
        keep = (names != "") & (det.confidence >= thr)
        det = det[keep]
        det.data["class_name"] = names[keep]
        return det


@dataclass
class UltralyticsKeypoints:
    """YOLO-pose weights trained on court keypoints (e.g. basketball-court-detection-2).

    `stretch`: resize the frame to a `stretch` x `stretch` square before predicting and scale
    the keypoints back. basketball-court-detection-2 is 576x576 (16:9 frames stretched), so a
    model trained on it should see frames stretched the same way."""

    weights: str | Path
    conf: float = 0.3
    imgsz: int = 1280
    device: str | None = None
    stretch: int | None = None

    def __post_init__(self):
        from ultralytics import YOLO  # noqa: PLC0415

        self._model = YOLO(str(self.weights))

    def detect_keypoints(self, frame: np.ndarray) -> sv.KeyPoints:
        h, w = frame.shape[:2]
        img = frame
        if self.stretch:
            import cv2  # noqa: PLC0415

            img = cv2.resize(frame, (self.stretch, self.stretch), interpolation=cv2.INTER_AREA)
        res = self._model.predict(
            img, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False
        )[0]
        kp = sv.KeyPoints.from_ultralytics(res)
        if self.stretch and len(kp):
            kp.xy = kp.xy * np.array([w / self.stretch, h / self.stretch], dtype=kp.xy.dtype)
        return kp

    def court_keypoints(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(K, 2) keypoints and (K,) confidences of the most confident court instance; all
        NaN / zero when no court is found."""
        kp = self.detect_keypoints(frame)
        k = int(self._model.model.kpt_shape[0]) if hasattr(self._model.model, "kpt_shape") else 0
        if len(kp) == 0:
            return np.full((k, 2), np.nan), np.zeros(k)
        conf = kp.keypoint_confidence
        if conf is None:
            conf = np.ones(kp.xy.shape[:2])
        score = kp.detection_confidence
        best = int(np.argmax(score if score is not None else conf.mean(axis=1)))
        return kp.xy[best].astype(float), conf[best].astype(float)


class UltralyticsPersonPose:
    """COCO body-pose weights (17 joints). Used only to check where players' feet are,
    independently of the player detector (scripts/foot_error.py)."""

    L_ANKLE, R_ANKLE = 15, 16

    def __init__(self, weights: str | Path, conf: float = 0.25, imgsz: int = 1280):
        from ultralytics import YOLO  # noqa: PLC0415

        self._model, self._conf, self._imgsz = YOLO(str(weights)), conf, imgsz

    def ankles(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """-> (N, 4) person boxes, (N, 2, 2) left / right ankle pixels, (N, 2) confidences."""
        r = self._model.predict(frame, imgsz=self._imgsz, conf=self._conf, verbose=False)[0]
        if len(r.boxes) == 0:
            return np.empty((0, 4)), np.empty((0, 2, 2)), np.empty((0, 2))
        k = r.keypoints.data.cpu().numpy()[:, [self.L_ANKLE, self.R_ANKLE]]
        return r.boxes.xyxy.cpu().numpy().astype(float), k[..., :2].astype(float), k[..., 2]


# Our detection classes, in the order used for every dataset we write (YOLO class ids).
DET_CLASSES = (PLAYER, BALL, REFEREE, RIM)
DET_MAP = dict(enumerate(DET_CLASSES))


def train_ultralytics(
    data_yaml: str | Path,
    base_weights: str | Path,
    project: str | Path,
    name: str,
    *,
    epochs: int = 50,
    imgsz: int = 1280,
    batch: int = 4,
    device: str | None = None,
    resume: bool = False,
    **overrides,
) -> Path:
    """Fine-tune YOLO weights (detection or pose, decided by the base weights) on a
    YOLO-format dataset. Returns the path of the best weights. With ``resume``, a run
    that left ``last.pt`` behind continues from it with its own saved settings."""
    from ultralytics import YOLO  # noqa: PLC0415

    last = Path(project).resolve() / name / "weights" / "last.pt"
    if resume and last.exists():  # carry on an interrupted run (e.g. a CUDA out-of-memory)
        model = YOLO(str(last))
        model.train(resume=True)
        return Path(model.trainer.best)
    model = YOLO(str(base_weights))
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(Path(project).resolve()),  # relative paths get nested under runs/detect
        name=name,
        exist_ok=True,
        workers=4,
        **overrides,
    )
    return Path(model.trainer.best)


class _NumpyDets:
    """The Results-like view ultralytics trackers expect: conf, cls, xywh; boolean indexing."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = np.asarray(xyxy, float).reshape(-1, 4)
        self.conf = np.asarray(conf, float).reshape(-1)
        self.cls = np.asarray(cls, float).reshape(-1)
        wh = self.xyxy[:, 2:] - self.xyxy[:, :2]
        self.xywh = np.c_[self.xyxy[:, :2] + wh / 2, wh]

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx) -> _NumpyDets:
        return _NumpyDets(self.xyxy[idx], self.conf[idx], self.cls[idx])


TRACKER_DEFAULTS = {
    "track_high_thresh": 0.25,
    "track_low_thresh": 0.1,
    "new_track_thresh": 0.25,
    "track_buffer": 30,
    "match_thresh": 0.8,
    "fuse_score": True,
    # BoT-SORT only
    "gmc_method": "sparseOptFlow",
    "proximity_thresh": 0.5,
    "appearance_thresh": 0.8,
    "with_reid": False,
    "model": "auto",
}


class _ExternalGMC:
    """Stand-in for ultralytics' GMC: returns a camera-motion warp computed elsewhere (our
    camera tracker already knows how the image moved between frames)."""

    method = "external"

    def __init__(self):
        self.warp = np.eye(2, 3)

    def apply(self, raw_frame, detections=None) -> np.ndarray:
        return self.warp

    def reset_params(self) -> None:
        self.warp = np.eye(2, 3)


class UltralyticsTracker:
    """ByteTrack or BoT-SORT (with global camera-motion compensation) from ultralytics, fed
    with our own detections. `update` returns one track id per detection (-1 = not tracked).

    `track_buffer` is in frames of the tracker's input (how long a lost track is kept)."""

    def __init__(self, kind: str, **params):
        from ultralytics.trackers.bot_sort import BOTSORT  # noqa: PLC0415
        from ultralytics.trackers.byte_tracker import BYTETracker  # noqa: PLC0415
        from ultralytics.utils import IterableSimpleNamespace  # noqa: PLC0415

        if kind not in ("bytetrack", "botsort"):
            raise ValueError(f"unknown tracker {kind!r}")
        args = IterableSimpleNamespace(**(TRACKER_DEFAULTS | params), tracker_type=kind)
        cls = BOTSORT if kind == "botsort" else BYTETracker
        self.kind = kind
        external = kind == "botsort" and params.get("gmc_method") == "external"
        if external:
            args.gmc_method = None
        self._t = cls(args)
        self._gmc = None
        if external:
            self._gmc = self._t.gmc = _ExternalGMC()

    def reset(self) -> None:
        self._t.reset()

    def update(
        self, det: sv.Detections, frame: np.ndarray | None = None, warp: np.ndarray | None = None
    ) -> np.ndarray:
        """`warp`: 2x3 image motion previous -> current frame, used when the tracker was built
        with gmc_method="external" (identity if None)."""
        if self._gmc is not None:
            self._gmc.warp = (
                np.eye(2, 3) if warp is None else np.asarray(warp, float).reshape(-1, 3)[:2]
            )
            frame = frame if frame is not None else np.zeros((1, 1, 3), np.uint8)
        ids = np.full(len(det), -1, dtype=int)
        cls = np.zeros(len(det)) if det.class_id is None else det.class_id
        conf = np.ones(len(det)) if det.confidence is None else det.confidence
        out = self._t.update(_NumpyDets(det.xyxy, conf, cls), frame)
        if len(out):
            ids[out[:, 7].astype(int)] = out[:, 4].astype(int)
        return ids


def evaluate_ultralytics(
    weights: str | Path, data_yaml: str | Path, *, imgsz: int = 1024, batch: int = 4
) -> dict[str, dict[str, float]]:
    """Per-class precision / recall / mAP50 / mAP50-95 of YOLO weights on a dataset's `val`
    split (ultralytics' P and R are taken at the confidence that maximizes mean F1), plus
    'all' and the number of ground-truth boxes per class."""
    from ultralytics import YOLO  # noqa: PLC0415

    m = YOLO(str(weights)).val(
        data=str(data_yaml), split="val", imgsz=imgsz, batch=batch, plots=False, verbose=False
    )
    b = m.box
    names = m.names
    out = {}
    for k, ci in enumerate(b.ap_class_index):
        out[names[int(ci)]] = dict(
            p=float(b.p[k]), r=float(b.r[k]), map50=float(b.ap50[k]), map50_95=float(b.ap[k])
        )
    out["all"] = dict(p=float(b.mp), r=float(b.mr), map50=float(b.map50), map50_95=float(b.map))
    nt = getattr(m, "nt_per_class", None)
    if nt is not None and len(nt) == len(names):
        for i, n in enumerate(nt):
            out.setdefault(names[i], {})["n_gt"] = int(n)
    return out
