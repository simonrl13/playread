"""Fine-tune a YOLO-pose court-keypoint model (33 points, basketball-court-detection-2).

    uv run --extra cv python scripts/train_keypoints.py \
        --src data/raw/roboflow/roboflow-jvuqo__basketball-court-detection-2_v22_yolov8 \
        --name court_kp_v1 [--base models/yolo26m-pose.pt --epochs 200 --imgsz 576 --hours 1.75]
    # fine-tune on the public set plus in-domain frames (folders with images/ + labels/)
    ... --base models/runs/court_kp_v1/weights/best.pt --extra data/interim/datasets/kp_g1_snap \
        --repeat 2 --name court_kp_g1_snap

The Roboflow export is 576x576 (broadcast frames stretched to a square), so training runs at
576. `--hours` is a hard wall-clock cap (ultralytics `time`; 0 = no cap); best.pt / last.pt and
results.csv are written every epoch under models/runs/<name>/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playread.cv.datasets import merge_yolo, pose_dataset_yaml
from playread.cv.detector import train_ultralytics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="YOLO pose export with data.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default="models/yolo26m-pose.pt")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--imgsz", type=int, default=576)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--hours", type=float, default=1.75, help="wall-clock cap; 0 = none")
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="added to train/")
    ap.add_argument("--repeat", type=int, default=1, help="copies of each --extra frame")
    a = ap.parse_args()
    dst = Path("data/interim/datasets") / a.name
    if a.extra:  # validation (best.pt choice) stays on the public valid split
        merge_yolo(a.src, a.extra, dst, repeat=a.repeat)
        data = pose_dataset_yaml(dst, dst / "data.yaml")
    else:
        data = pose_dataset_yaml(a.src, dst / "data.yaml")
    best = train_ultralytics(
        data,
        a.base,
        "models/runs",
        a.name,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        time=a.hours or None,
        patience=a.patience,
        seed=0,
    )
    print(f"best weights: {best}")


if __name__ == "__main__":
    main()
