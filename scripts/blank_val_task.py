"""Pick live-play frames for a validation task labelled from scratch (no pre-labels) and
create it in the local CVAT.

    uv run --extra cv python scripts/blank_val_task.py --video data/raw/video/<id>/full.mp4 \
        --frames data/interim/cv/<id>/full_r1/cache/frames.parquet \
        --runs data/interim/cv/<id>/clock/runs.csv \
        --exclude-dir data/interim/labelling/val/g2/boxes data/interim/labelling/val/g2/keypoints \
        --n 15 --out data/interim/labelling/val_blank/g2 --task val-g2-boxes-blank --prefix g2

Frames: inside clock-running runs (live play), camera mapped (wide game view), at least
--min-gap-s (20 s: a different play) from any image already under --exclude-dir (names
"<prefix>_t<sec>_f<frame>.jpg"), spread evenly over the live time.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.court.spec import FIBA
from playread.cv.cvat import project_labels
from playread.cv.cvat_client import CvatClient


def pick(frames: pd.DataFrame, runs: pd.DataFrame, taken_t: np.ndarray, n: int, gap: float):
    f = frames[frames["how"] != "lost"]
    t = f["t"].to_numpy(float)
    live = np.zeros(len(f), bool)
    for r in runs.itertuples():
        live |= (t >= r.t0 + 1.0) & (t <= r.t1 - 1.0)
    ok = live.copy()
    for tt in taken_t:
        ok &= np.abs(t - tt) >= gap
    cand = f[ok]
    if len(cand) < n:
        raise SystemExit(f"only {len(cand)} candidate frames")
    chosen, used = [], list(taken_t)
    ct = cand["t"].to_numpy(float)
    for q in np.linspace(0, len(cand) - 1, n).astype(int):  # n targets, even over live time
        free = np.array([all(abs(x - u) >= gap for u in used) for x in ct])
        if not free.any():
            break
        k = int(np.flatnonzero(free)[np.argmin(np.abs(np.flatnonzero(free) - q))])
        chosen.append(int(cand["frame"].iloc[k]))
        used.append(ct[k])
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--exclude-dir", type=Path, nargs="*", default=[])
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--min-gap-s", type=float, default=20.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--project", default="playread-nbb")
    a = ap.parse_args()
    taken = [
        float(m.group(1))
        for d in a.exclude_dir
        for p in d.rglob(f"{a.prefix}_t*_f*.jpg")
        if (m := re.search(r"_t(\d+)_f", p.name))
    ]
    frames = pd.read_parquet(a.frames)
    chosen = pick(frames, pd.read_csv(a.runs), np.array(taken), a.n, a.min_gap_s)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    img_dir = a.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fr in chosen:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, img = cap.read()
        if not ok:
            continue
        p = img_dir / f"{a.prefix}_t{int(fr / fps):05d}_f{fr:06d}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        paths.append(p)
    cap.release()
    c = CvatClient.from_env()
    pid = c.project(a.project, project_labels(FIBA))
    if c.task_by_name(pid, a.task) is not None:
        raise SystemExit(f"task {a.task} exists; not touching it")
    tid = c.create_task(pid, a.task, sorted(paths), "Validation")
    print(
        f"task {a.task} (id {tid}): {len(paths)} frames, no pre-labels; excluded "
        f"{len(taken)} existing frames by >= {a.min_gap_s:.0f} s"
    )
    print("\n".join(p.name for p in sorted(paths)))


if __name__ == "__main__":
    main()
