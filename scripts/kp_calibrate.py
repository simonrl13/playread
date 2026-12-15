"""Re-calibrate a cached CV run with the court-keypoint model (instead of the camera tracker).

    uv run --extra cv python scripts/kp_calibrate.py --video data/raw/video/<id>/full.mp4 \
        --cache data/interim/cv/<id>/full_r1/cache \
        --weights models/runs/court_kp_v1/weights/best.pt --out data/interim/cv/<id>/full_kp1

Writes <out>/cache with the same detections and tracker ids, `frames.H` from the keypoint
model (smoothed within camera segments; `how` = kp / kp_interp / camera / lost) and court
x, y re-projected. Then run the usual pipeline on it; it finds the cache and skips the video
pass:

    uv run --extra cv python scripts/cv_track.py --out data/interim/cv/<id>/full_kp1 ...

`--fallback` keeps the camera tracker's homography on frames where the keypoint fit fails.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.court.spec import get_spec
from playread.cv.detector import UltralyticsKeypoints
from playread.cv.kp_calib import keypoint_calibration, reproject_dets


def read_frames(video: Path, numbers):
    """Yield (frame number, image) for sorted frame numbers: grab through short gaps, seek
    across long ones."""
    cap = cv2.VideoCapture(str(video))
    pos = -1
    for f in numbers:
        if f - pos > 300 or f <= pos:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            pos = f - 1
        while pos < f - 1:
            cap.grab()
            pos += 1
        ok = cap.grab()
        pos = f
        yield f, (cap.retrieve()[1] if ok else None)
    cap.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--spec", default="FIBA")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--cut-threshold", type=float, default=0.5)
    ap.add_argument("--fallback", action="store_true")
    a = ap.parse_args()
    spec = get_spec(a.spec)
    frames = pd.read_parquet(a.cache / "frames.parquet").sort_values("frame")
    frames = frames.reset_index(drop=True)
    dets = pd.read_parquet(a.cache / "dets.parquet")
    model = UltralyticsKeypoints(a.weights, conf=0.25, imgsz=576, stretch=576)
    kpts, confs, size = [], [], None
    t0 = time.time()
    for k, (_, img) in enumerate(read_frames(a.video, frames["frame"].tolist())):
        if img is None:
            kpts.append(np.full((33, 2), np.nan))
            confs.append(np.zeros(33))
            continue
        size = (img.shape[1], img.shape[0])
        kp, c = model.court_keypoints(img)
        kpts.append(kp)
        confs.append(c)
        if (k + 1) % 2000 == 0:
            print(f"  {k + 1}/{len(frames)} frames, {time.time() - t0:.0f}s", flush=True)
    out_frames = keypoint_calibration(
        frames,
        kpts,
        confs,
        spec,
        size,
        cut_threshold=a.cut_threshold,
        min_conf=a.min_conf,
        fallback=frames["H"] if a.fallback else None,
    )
    out_dets = reproject_dets(dets, out_frames)
    dst = a.out / "cache"
    dst.mkdir(parents=True, exist_ok=True)
    out_frames.to_parquet(dst / "frames.parquet")
    out_dets.to_parquet(dst / "dets.parquet")
    for name in ("scoreboard.npy", "thumbs.npy"):
        shutil.copy2(a.cache / name, dst / name)
    meta = json.loads((a.cache / "meta.json").read_text())
    meta |= {"calibration": "keypoints", "weights": str(a.weights), "fallback": a.fallback}
    (dst / "meta.json").write_text(json.dumps(meta))
    np.savez_compressed(dst / "keypoints.npz", kpts=np.array(kpts), conf=np.array(confs))
    summary = {
        "frames": len(out_frames),
        "how": out_frames["how"].value_counts().to_dict(),
        "camera_how": frames["how"].value_counts().to_dict(),
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(summary, indent=1))
    (a.out / "kp_calibration.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
