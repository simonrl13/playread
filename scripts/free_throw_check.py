"""Where does the pipeline put free-throw shooters? An end-to-end position check with a known
answer: the shooter stands just behind the free-throw line, in front of the rim (y = 0).

    uv run --extra cv python scripts/free_throw_check.py --video data/raw/video/<id>/full.mp4 \
        --court-weights models/runs/court_kp_g1_snap_long/weights/best.pt \
        --det-weights models/runs/det_r1/weights/best.pt --out data/interim/eval/foot_g1/ft.csv

Offsets are in the shooter's frame: `behind` = m behind the free-throw line, `toward_camera` =
m off the rim line towards the near sideline. The same is reported for the point between the
ankles, for several assumed ankle heights (configs/foot_error.yaml): the height that puts
shooters on the rim line is the one to trust.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.config import load_config, load_yaml
from playread.court.keypoints import fit_keypoint_homography, image_to_court
from playread.court.spec import get_spec
from playread.cv.detector import (
    DET_MAP,
    UltralyticsDetector,
    UltralyticsKeypoints,
    UltralyticsPersonPose,
)
from playread.tracking.foot_error import FootErrorConfig, floor_point, match_poses
from playread.tracking.project import feet_points


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--court-weights", required=True)
    ap.add_argument("--det-weights", required=True)
    ap.add_argument("--pose-weights", default="models/yolo26m-pose.pt")
    ap.add_argument("--frames", default="free_throws_g1", help="configs/<name>.yaml")
    ap.add_argument("--spec", default="FIBA")
    ap.add_argument("--max-dist", type=float, default=2.0, help="m, shooter from the spot")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    spec, cfg = get_spec(a.spec), load_config(FootErrorConfig, "foot_error")
    court = UltralyticsKeypoints(a.court_weights, conf=0.25, imgsz=576, stretch=576)
    det = UltralyticsDetector(a.det_weights, class_map=DET_MAP, imgsz=1024, conf={"player": 0.25})
    pose = UltralyticsPersonPose(a.pose_weights)
    line = spec.half_length - spec.key_length
    cap = cv2.VideoCapture(str(a.video))
    rows = []
    for trip, frames in enumerate(load_yaml(a.frames)["trips"]):
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            _, img = cap.read()
            k, c = court.court_keypoints(img)
            H = fit_keypoint_homography(k, spec, conf=c, image_size=img.shape[1::-1]).H
            boxes = det.detect(img).xyxy.astype(float)
            if H is None or len(boxes) == 0:
                print(f"frame {f}: no court or no players")
                continue
            xy = image_to_court(H, feet_points(boxes))
            side = np.sign(np.median(xy[:, 0]))
            d = np.hypot(xy[:, 0] - side * line, xy[:, 1])
            s = int(d.argmin())
            if d[s] > a.max_dist:
                print(f"frame {f}: nobody near the line")
                continue
            row = {"trip": trip, "frame": f, "side": int(side)}
            row |= {"behind": line - side * xy[s, 0], "toward_camera": -xy[s, 1]}
            pb, ankles, conf = pose.ankles(img)
            m = match_poses(boxes, pb, conf, cfg)[s]
            for h in (cfg.ankle_height_range[0], cfg.ankle_height, cfg.ankle_height_range[1]):
                p = [np.nan, np.nan]
                if m >= 0:
                    px = floor_point(ankles[[m]], boxes[[s]], h)
                    p = image_to_court(H, px)[0]
                row |= {f"ankle_{h:g}_behind": line - side * p[0]}
                row |= {f"ankle_{h:g}_toward_camera": -p[1]}
            rows.append(row)
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    trips = df.drop(columns="frame").groupby("trip").median()
    print(trips.round(2).to_string())
    print(f"\n{len(df)} frames, {len(trips)} trips; median and spread (sd) over trips:")
    print(trips.agg(["median", "std"]).round(2).T.to_string())


if __name__ == "__main__":
    main()
