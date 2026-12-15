"""Tracking metrics (MOTA, IDF1, ID switches / min) of the CV trackers vs a labelled clip.

    uv run python scripts/eval_tracking.py --gt data/labels/<clip>/gt/gt.txt \
        --cache data/interim/cv/<video>/<run>/cache --frame-start 41500 --frame-step 3 --fps 29.97

`--gt`: MOT 1.1 export of a CVAT tracking task (players only). CVAT numbers task frames
1, 2, ...; video frame = frame_start + (task_frame - 1) * frame_step. Only frames the
pipeline processed (cache/frames.parquet) are scored. Every tracker column in
cache/dets.parquet (trk_bytetrack, trk_botsort) is reported. Stitched ids live in court
coordinates (tracking.parquet) and are not scored here yet.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from playread.tracking.mot_eval import mot_metrics, read_mot, tracker_predictions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True, help="dir with dets/frames.parquet")
    ap.add_argument("--frame-start", type=int, default=0)
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--fps", type=float, required=True, help="video frames per second")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    gt = read_mot(a.gt)
    gt["frame"] = a.frame_start + (gt["frame"] - 1) * a.frame_step
    dets = pd.read_parquet(a.cache / "dets.parquet")
    processed = set(pd.read_parquet(a.cache / "frames.parquet")["frame"])
    gt = gt[gt["frame"].isin(processed)]
    frames = set(gt["frame"])
    res = {}
    for col in [c for c in dets.columns if c.startswith("trk_")]:
        pred = tracker_predictions(dets, col.removeprefix("trk_"))
        pred = pred[pred["frame"].isin(frames)]
        res[col.removeprefix("trk_")] = mot_metrics(gt, pred, mode="iou", thr=a.iou, fps=a.fps)
    print(f"{len(frames)} scored frames, {gt['id'].nunique()} labelled people")
    keys = ["mota", "idf1", "id_switches", "id_switches_per_min", "fragmentations", "fp", "fn"]
    print("| tracker | " + " | ".join(keys) + " |")
    print("|---" * (len(keys) + 1) + "|")
    for name, m in res.items():
        vals = [f"{m[k]:.3f}" if isinstance(m[k], float) else str(m[k]) for k in keys]
        print(f"| {name} | " + " | ".join(vals) + " |")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
