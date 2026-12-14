"""Per-class detector metrics on a labelled YOLO folder (images/ + labels/), e.g. the g2
validation frames exported from CVAT, for one or more weights.

    uv run --extra cv python scripts/eval_detector.py --folder data/interim/datasets/nbb_val_g2 \
        --weights models/runs/det_public_v1/weights/best.pt models/runs/det_r1/weights/best.pt \
        --out data/interim/eval/det_r1_val_g2.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from playread.cv.detector import DET_CLASSES, evaluate_ultralytics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    data = a.folder / "eval.yaml"
    data.write_text(
        yaml.safe_dump(
            {
                "path": str(a.folder.resolve()),
                "train": "images",
                "val": "images",
                "names": dict(enumerate(DET_CLASSES)),
            },
            sort_keys=False,
        )
    )
    res = {w: evaluate_ultralytics(w, data, imgsz=a.imgsz) for w in a.weights}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    for w, r in res.items():
        print(w)
        for c, m in r.items():
            print(
                f"  {c:8s} "
                + " ".join(
                    f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()
                )
            )


if __name__ == "__main__":
    main()
