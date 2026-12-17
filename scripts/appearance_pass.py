"""Jersey colour reading and a small crop for every cached person detection.

    uv run --no-sync python scripts/appearance_pass.py --video data/raw/video/<id>/full.mp4 \
        --run data/interim/cv/<id>/full_kp3 --runs data/interim/cv/<id>/clock/runs.csv \
        --out data/interim/cv/<id>/appearance

One parquet per live stretch (resumes): row (index of the detection in the cache), visible,
white, black, red (playread.cv.appearance) and jpeg. The crops are footage: they stay in the
gitignored data folder.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import pandas as pd

from playread.cv.appearance import jersey_reading, person_jpeg

BOX = ["x0", "y0", "x1", "y1"]


def stretch(video: str, people: pd.DataFrame, out: Path) -> int:
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(video)
    frames = sorted(people["frame"].unique())
    groups = dict(tuple(people.groupby("frame")))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames[0]))
    rows, pos = [], int(frames[0])
    for f in frames:
        while pos < f:
            cap.grab()
            pos += 1
        ok, img = cap.read()
        pos += 1
        if not ok:
            break
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        g = groups[f]
        boxes = g[BOX].to_numpy(float)
        for k, idx in enumerate(g.index):
            v = jersey_reading(lab, boxes[k], boxes[[i for i in range(len(boxes)) if i != k]])
            rows.append((idx, *v, person_jpeg(img, boxes[k])))
    cap.release()
    cols = ["row", "visible", "white", "black", "red", "jpeg"]
    pd.DataFrame(rows, columns=cols).to_parquet(out)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(a.run / "cache" / "dets.parquet")
    d = d.loc[d["cls"] != "ball", ["frame", "t", *BOX]]
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = {}
        for k, r in enumerate(pd.read_csv(a.runs).itertuples()):
            out = a.out / f"{k:03d}.parquet"
            part = d[(d["t"] >= r.t0 - 0.2) & (d["t"] <= r.t1 + 0.2)]
            if not out.exists() and len(part):
                jobs[pool.submit(stretch, a.video, part.drop(columns="t"), out)] = k
        for j in as_completed(jobs):
            print(f"stretch {jobs[j]}: {j.result()} crops", flush=True)


if __name__ == "__main__":
    main()
