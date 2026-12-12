"""Detector interface. THE ONLY MODULE THAT MAY IMPORT ultralytics (AGPL-3.0, see CLAUDE.md).

Everything else depends on the `Detector` / `KeypointDetector` protocols and gets
`supervision` objects back, so the backend can be swapped for a permissive one (e.g. RF-DETR,
Apache-2.0) by adding a class here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import supervision as sv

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
    """YOLO-pose weights trained on court keypoints (e.g. basketball-court-detection-2)."""

    weights: str | Path
    conf: float = 0.3
    imgsz: int = 1280
    device: str | None = None

    def __post_init__(self):
        from ultralytics import YOLO  # noqa: PLC0415

        self._model = YOLO(str(self.weights))

    def detect_keypoints(self, frame: np.ndarray) -> sv.KeyPoints:
        res = self._model.predict(
            frame, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False
        )[0]
        return sv.KeyPoints.from_ultralytics(res)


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
    **overrides,
) -> Path:
    """Fine-tune YOLO weights (detection or pose, decided by the base weights) on a
    YOLO-format dataset. Returns the path of the best weights."""
    from ultralytics import YOLO  # noqa: PLC0415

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
