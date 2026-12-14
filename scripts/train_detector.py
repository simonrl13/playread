"""Fine-tune the player/ball/referee/rim detector.

    uv run python scripts/train_detector.py --src data/raw/roboflow/<player-det export> \
        --name det_public_v1 [--base models/yolo26m.pt --epochs 50 --imgsz 1280 --batch 4]

    # round-based: an already remapped dataset plus corrected NBB frames (oversampled)
    uv run python scripts/train_detector.py --dataset data/interim/datasets/det_public_v1 \
        --extra data/interim/datasets/nbb_r1_g1 --extra-repeat 3 --name det_r1 \
        --base models/runs/det_public_v1/weights/best.pt --epochs 30
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playread.cv.datasets import ROBOFLOW_PLAYER_DET, merge_yolo, remap_yolo_dataset
from playread.cv.detector import train_ultralytics


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--src", type=Path, help="YOLO export (Roboflow classes)")
    src.add_argument("--dataset", type=Path, help="dataset already in DET_CLASSES order")
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="images/ + labels/ dirs")
    ap.add_argument("--extra-repeat", type=int, default=1)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default="models/yolo26m.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    out = Path("data/interim/datasets") / a.name
    if a.src is not None:
        data = remap_yolo_dataset(a.src, out, ROBOFLOW_PLAYER_DET)
        if a.extra:
            data = merge_yolo(out, a.extra, out.with_name(a.name + "_merged"), a.extra_repeat)
    else:
        data = merge_yolo(a.dataset, a.extra, out, a.extra_repeat)
    best = train_ultralytics(
        data, a.base, "models/runs", a.name, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch
    )
    print(f"best weights: {best}")


if __name__ == "__main__":
    main()
