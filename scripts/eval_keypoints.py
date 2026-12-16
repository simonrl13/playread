"""Evaluate a court-keypoint model on a labelled YOLO pose split.

    uv run --extra cv python scripts/eval_keypoints.py \
        --weights models/runs/court_kp_v1/weights/best.pt \
        --src data/raw/roboflow/roboflow-jvuqo__basketball-court-detection-2_v22_yolov8 --split test

Reports keypoint visibility precision / recall, PCK, the homography fit rate and the court
error in meters (each labelled point mapped to the court with the predicted homography vs
its true position), plus the same error for a homography fitted to the labels themselves
(the label noise floor). The public dataset is NBA courts: use --spec NBA for it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.court.spec import get_spec
from playread.cv.datasets import read_yolo_pose_labels
from playread.cv.detector import UltralyticsKeypoints
from playread.cv.keypoint_eval import evaluate_frame, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--src", type=Path, nargs="+", required=True, help="datasets, pooled")
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--spec", default="NBA")
    ap.add_argument("--imgsz", type=int, default=576)
    ap.add_argument("--min-conf", type=float, default=0.5, help="keypoint confidence")
    ap.add_argument("--out", type=Path, default=None, help="JSON summary")
    ap.add_argument("--frames-csv", type=Path, default=None, help="one row per frame")
    a = ap.parse_args()
    spec = get_spec(a.spec)
    model = UltralyticsKeypoints(a.weights, conf=0.25, imgsz=a.imgsz)
    results, names = [], []
    for img_path in [p for src in a.src for p in sorted((src / a.split / "images").iterdir())]:
        lab = img_path.parents[1] / "labels" / (img_path.stem + ".txt")
        if not lab.exists():
            continue
        img = cv2.imread(str(img_path))
        objs = read_yolo_pose_labels(lab, img.shape[1], img.shape[0])
        if not objs:
            continue
        pred, conf = model.court_keypoints(img)
        results.append(evaluate_frame(pred, conf, objs[0]["kpts"], spec, min_conf=a.min_conf))
        names.append(img_path.name)
    s = summarize(results)
    s |= {"weights": str(a.weights), "split": a.split, "spec": spec.name, "min_conf": a.min_conf}
    print(json.dumps(s, indent=1))
    if a.frames_csv:
        a.frames_csv.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "image": n,
                "n_gt": r.n_gt,
                "n_pred": r.n_pred,
                "n_found": r.n_tp_vis,
                "median_px": float(np.median(r.dist_px)) if len(r.dist_px) else np.nan,
                "within_10px": int((r.dist_px <= 10).sum()),
                "fit_ok": r.fit_ok,
                "err_m": float(np.median(r.err_m)) if len(r.err_m) else np.nan,
                "floor_err_m": float(np.median(r.gt_err_m)) if len(r.gt_err_m) else np.nan,
            }
            for n, r in zip(names, results, strict=True)
        ]
        pd.DataFrame(rows).to_csv(a.frames_csv, index=False)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(s, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
