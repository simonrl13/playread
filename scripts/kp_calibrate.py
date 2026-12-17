"""Re-calibrate a cached CV run with the court-keypoint model (instead of the camera tracker).

    uv run --extra cv python scripts/kp_calibrate.py --video data/raw/video/<id>/full.mp4 \
        --cache data/interim/cv/<id>/full_r1/cache \
        --weights models/runs/court_kp_v1/weights/best.pt --out data/interim/cv/<id>/full_kp1

Writes <out>/cache with the same detections and tracker ids, `frames.H` from the keypoint
model (smoothed within camera segments; `how` = kp / kp_interp / camera / lost) and court
x, y re-projected. Then run the usual pipeline on it; it finds the cache and skips the video
pass:

    uv run --extra cv python scripts/cv_track.py --out data/interim/cv/<id>/full_kp1 ...

`--keypoints <run>/cache/keypoints.npz` re-fits from saved model output without the GPU pass.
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


def run_model(video: Path, weights: str, numbers: list[int]):
    """-> one (33, 2) keypoint array and (33,) confidences per frame, and the frame size."""
    model = UltralyticsKeypoints(weights, conf=0.25, imgsz=576, stretch=576)
    kpts, confs, size = [], [], None
    t0 = time.time()
    for k, (_, img) in enumerate(read_frames(video, numbers)):
        if img is None:
            kpts.append(np.full((33, 2), np.nan))
            confs.append(np.zeros(33))
            continue
        size = (img.shape[1], img.shape[0])
        kp, c = model.court_keypoints(img)
        kpts.append(kp)
        confs.append(c)
        if (k + 1) % 2000 == 0:
            print(f"  {k + 1}/{len(numbers)} frames, {time.time() - t0:.0f}s", flush=True)
    return kpts, confs, size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--spec", default="FIBA")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--cut-threshold", type=float, default=0.5)
    ap.add_argument("--keypoints", type=Path, help="saved keypoints.npz: skip the model")
    ap.add_argument("--smooth-window", type=int, default=5, help="frames; 1 = no smoothing")
    ap.add_argument("--foot-raise", type=float, default=0.0, help="see configs/foot_error.yaml")
    ap.add_argument("--fallback", action="store_true")
    a = ap.parse_args()
    spec = get_spec(a.spec)
    frames = pd.read_parquet(a.cache / "frames.parquet").sort_values("frame")
    frames = frames.reset_index(drop=True)
    dets = pd.read_parquet(a.cache / "dets.parquet")
    t0 = time.time()
    if a.keypoints:
        saved = np.load(a.keypoints)
        kpts, confs = list(saved["kpts"]), list(saved["conf"])
        cap = cv2.VideoCapture(str(a.video))
        size = tuple(int(cap.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    else:
        kpts, confs, size = run_model(a.video, a.weights, frames["frame"].tolist())
    dst = a.out / "cache"
    dst.mkdir(parents=True, exist_ok=True)
    # first, so that a later failure doesn't cost another GPU pass
    np.savez_compressed(dst / "keypoints.npz", kpts=np.array(kpts), conf=np.array(confs))
    out_frames = keypoint_calibration(
        frames,
        kpts,
        confs,
        spec,
        size,
        cut_threshold=a.cut_threshold,
        min_conf=a.min_conf,
        smooth_window=a.smooth_window,
        fallback=frames["H"] if a.fallback else None,
    )
    out_dets = reproject_dets(dets, out_frames, a.foot_raise)
    out_frames.to_parquet(dst / "frames.parquet")
    out_dets.to_parquet(dst / "dets.parquet")
    for name in ("scoreboard.npy", "thumbs.npy"):
        shutil.copy2(a.cache / name, dst / name)
    meta = json.loads((a.cache / "meta.json").read_text())
    meta |= {
        "calibration": "keypoints",
        "weights": str(a.weights),
        "fallback": a.fallback,
        "foot_raise": a.foot_raise,
    }
    (dst / "meta.json").write_text(json.dumps(meta))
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
