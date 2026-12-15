"""Fine-tune a YOLO-pose court-keypoint model (33 points, basketball-court-detection-2).

    uv run --extra cv python scripts/train_keypoints.py \
        --src data/raw/roboflow/roboflow-jvuqo__basketball-court-detection-2_v22_yolov8 \
        --name court_kp_v1 [--base models/yolo26m-pose.pt --epochs 200 --imgsz 576 --hours 1.75]

The Roboflow export is 576x576 (broadcast frames stretched to a square), so training runs at
576. `--hours` is a hard wall-clock cap (ultralytics `time`); best.pt / last.pt and
results.csv are written every epoch under models/runs/<name>/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playread.cv.datasets import pose_dataset_yaml
from playread.cv.detector import train_ultralytics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="YOLO pose export with data.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default="models/yolo26m-pose.pt")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--imgsz", type=int, default=576)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--hours", type=float, default=1.75, help="wall-clock cap")
    ap.add_argument("--patience", type=int, default=50)
    a = ap.parse_args()
    data = pose_dataset_yaml(a.src, Path("data/interim/datasets") / a.name / "data.yaml")
    best = train_ultralytics(
        data,
        a.base,
        "models/runs",
        a.name,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        time=a.hours,
        patience=a.patience,
        seed=0,
    )
    print(f"best weights: {best}")


if __name__ == "__main__":
    main()
