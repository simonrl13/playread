"""Position error at players' feet on the hand-labelled court frames (see
playread.tracking.foot_error). No new labels: the feet come from a body-pose model that has
nothing to do with the player detector or the court model.

    uv run --extra cv python scripts/foot_error.py --video data/raw/video/<id>/full.mp4 \
        --labels data/interim/datasets/nbb_kp_g1 \
        data/interim/datasets/nbb_kp_g1_test --cache data/interim/cv/<id>/full_kp2/cache \
        data/interim/cv/<id>/full_r1/cache --out data/interim/eval/foot_g1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.config import load_config
from playread.court.keypoints import fit_keypoint_homography
from playread.court.spec import get_spec
from playread.cv.datasets import read_yolo_pose_labels
from playread.cv.detector import UltralyticsPersonPose
from playread.tracking.foot_error import FootErrorConfig, frame_foot_errors, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, nargs="+", required=True)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--cache", type=Path, nargs="+", required=True, help="runs to score")
    ap.add_argument("--max-diff", type=float, default=4.0, help="mean gray-level difference")
    ap.add_argument("--pose-weights", default="models/yolo26m-pose.pt")
    ap.add_argument("--spec", default="FIBA")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    spec, cfg = get_spec(a.spec), load_config(FootErrorConfig, "foot_error")
    pose = UltralyticsPersonPose(a.pose_weights)
    refs = {}
    cap = cv2.VideoCapture(str(a.video))
    for img_path in [p for d in a.labels for p in sorted((d / a.split / "images").iterdir())]:
        # the exported images are stretched to the court model's input size: use the video
        # frame, after checking it is the same picture
        frame = int(img_path.stem.split("_f")[1])
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        _, img = cap.read()
        small = cv2.imread(str(img_path))
        size = (small.shape[1], small.shape[0])
        diff = np.abs(cv2.resize(img, size, interpolation=cv2.INTER_AREA).astype(int) - small)
        if diff.mean() > a.max_diff:
            raise SystemExit(f"{img_path.name} is not video frame {frame} ({diff.mean():.1f})")
        lab = img_path.parents[1] / "labels" / (img_path.stem + ".txt")
        k = read_yolo_pose_labels(lab, img.shape[1], img.shape[0])[0]["kpts"]
        H = fit_keypoint_homography(k, spec).H
        if H is not None:
            refs[frame] = (H, pose.ankles(img))
    a.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for cache in a.cache:
        name = cache.parent.name
        Hs = pd.read_parquet(cache / "frames.parquet").set_index("frame")["H"]
        dets = pd.read_parquet(cache / "dets.parquet")
        dets = dets[dets["cls"] == "player"]
        main_run = (cfg.ankle_height, 0.0)
        variants = [main_run, (cfg.ankle_height, cfg.foot_raise)]
        variants += [(h, 0.0) for h in cfg.ankle_height_range]
        for h, up in variants:
            rows = []
            for f, (H, poses) in refs.items():
                if Hs.get(f) is None:
                    print(f"{name}: no court on frame {f}")
                    continue
                b = dets.loc[dets["frame"] == f, ["x0", "y0", "x1", "y1"]].to_numpy(float)
                Hp = np.asarray(Hs[f], float).reshape(3, 3)
                rows.append(frame_foot_errors(b, poses, Hp, H, spec, cfg, h, up).assign(frame=f))
            df = pd.concat(rows, ignore_index=True)
            report[f"{name} ankle={h:g} raise={up:g}"] = summarize(df)
            if (h, up) == main_run:
                df.to_csv(a.out / f"{name}.csv", index=False)
    (a.out / "summary.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
