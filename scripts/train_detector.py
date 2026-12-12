"""Fine-tune the player/ball/referee/rim detector.

    uv run python scripts/train_detector.py --src data/raw/roboflow/<player-det export> \
        --name det_public_v1 [--base models/yolo26m.pt --epochs 50 --imgsz 1280 --batch 4]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playread.cv.datasets import ROBOFLOW_PLAYER_DET, remap_yolo_dataset
from playread.cv.detector import train_ultralytics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="YOLO export (Roboflow classes)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default="models/yolo26m.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    data = remap_yolo_dataset(a.src, Path("data/interim/datasets") / a.name, ROBOFLOW_PLAYER_DET)
    best = train_ultralytics(
        data, a.base, "models/runs", a.name, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch
    )
    print(f"best weights: {best}")


if __name__ == "__main__":
    main()
