"""Create a blank court-keypoint labelling task (no pre-labels) for one game in the local CVAT.

    uv run --no-sync python scripts/kp_label_task.py --video data/raw/video/Yft3KKokLs4/full.mp4 \
        --run data/interim/cv/Yft3KKokLs4/full_r1 \
        --exclude-dir data/interim/labelling/round1/g1/keypoints/images \
        --out data/interim/labelling/kp_g1 --task kp-g1 --prefix g1 [--dry-run]

Frames come from the run's cache (live play only), inside its game-view segments
(segments.csv: no replays, other-game inserts or close-ups), away from camera cuts, spread
evenly over the game. No homography fit is used to choose them, so views the current models
map badly are not left out. Writes images/ (names
"<prefix>_t<sec>_f<frame>.jpg") and manifest.csv. Settings: configs/kp_labelling.yaml.
--test makes a task of test frames only: settings from test_sampling, one job, subset
Validation. --skip leaves out frames rejected after looking at them (name a frame number);
the next nearest candidate at least min_gap_s away is taken instead.
--dry-run writes the frames but does not touch CVAT. An existing task is never modified.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.config import load_yaml
from playread.court.spec import FIBA
from playread.cv.cvat import project_labels
from playread.cv.cvat_client import CvatClient
from playread.cv.kp_labelling import free_of_cuts, in_game_segments, spread_pick


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True, help="cv_track run: cache/, segments.csv")
    ap.add_argument("--exclude-dir", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--config", default="kp_labelling")
    ap.add_argument("--test", action="store_true", help="test frames only (test_sampling)")
    ap.add_argument("--skip", type=int, nargs="*", default=[], help="frames rejected by eye")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    s = cfg["test_sampling" if a.test else "sampling"]

    c = pid = None
    if not a.dry_run:  # fail before extracting anything if the task already exists
        c = CvatClient.from_env()
        pid = c.project(cfg["cvat"]["project"], project_labels(FIBA))
        if c.task_by_name(pid, a.task) is not None:
            raise SystemExit(f"task {a.task} exists; not touching it")

    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    taken = np.array(
        [
            int(m.group(1)) / fps
            for d in a.exclude_dir
            for p in d.rglob(f"{a.prefix}_t*_f*.jpg")
            if (m := re.search(r"_f(\d+)\.jpg$", p.name))
        ]
    )
    frames = pd.read_parquet(a.run / "cache" / "frames.parquet")
    keep = free_of_cuts(frames["t"], frames["cut"], s["cut_threshold"], s["cut_margin_s"])
    keep &= in_game_segments(frames["frame"], pd.read_csv(a.run / "segments.csv"))
    for fr in a.skip:  # the rejected view lasts longer than one frame
        keep &= (frames["t"] - fr / fps).abs() >= 2.0
    frames = frames[keep]
    frames = frames.sort_values("t").reset_index(drop=True)

    img_dir = a.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob(f"{a.prefix}_t*_f*.jpg"):  # this script's own output from a re-run
        old.unlink()
    rows = []

    def accept(i: int) -> bool:
        fr = int(frames["frame"].iloc[i])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, img = cap.read()
        if not ok:
            return False
        p = img_dir / f"{a.prefix}_t{int(fr / fps):05d}_f{fr:06d}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"image": p.name, "frame": fr, "t": round(fr / fps, 2)})
        return True

    spread_pick(frames["t"].to_numpy(), s["n"], s["min_gap_s"], taken, s["exclude_gap_s"], accept)
    cap.release()
    man = pd.DataFrame(rows).sort_values("t")
    man.to_csv(a.out / "manifest.csv", index=False)
    print(
        f"{len(man)} frames from {len(frames)} candidates, "
        f"t {man['t'].min():.0f}-{man['t'].max():.0f} s; excluded {len(taken)} existing "
        f"frames by >= {s['exclude_gap_s']} s -> {a.out}"
    )
    if a.dry_run:
        return
    paths = [img_dir / n for n in man["image"]]
    if a.test:
        tid = c.create_task(pid, a.task, paths, "Validation")
    else:
        tid = c.create_task(pid, a.task, paths, "Train", cfg["cvat"].get("segment_size"))
    print(f"task {a.task} (id {tid}): {len(paths)} frames, no pre-labels")
    print(f"open: {c.url}/tasks/{tid}")


if __name__ == "__main__":
    main()
