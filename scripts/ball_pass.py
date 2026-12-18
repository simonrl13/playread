"""Ball candidates on every video frame of live play, weak ones included.

    uv run --no-sync python scripts/ball_pass.py --video data/raw/video/<id>/full.mp4 \
        --runs data/interim/cv/<id>/clock/runs.csv --weights models/runs/det_r1/weights/best.pt \
        --out data/interim/cv/<id>/ball/det_r1.parquet

The tracking run looks at every third frame and keeps balls above 0.15. Who holds the ball is
decided over time (tracking/ball_path.py), so weak candidates are worth keeping here.
Saves after every live stretch and resumes. Output: frame, conf, x0, y0, x1, y1.
"""

from __future__ import annotations

import argparse
import queue
import threading
import time
from pathlib import Path

import cv2
import pandas as pd

from playread.cv.detector import BALL, DET_MAP, UltralyticsDetector


def reader(video: str, spans: list[tuple[int, int, int]], q: queue.Queue, every: int) -> None:
    cap = cv2.VideoCapture(video)
    for k, a, b in spans:
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        for i in range(a, b):
            if not cap.grab():
                break
            if (i - a) % every == 0:
                q.put((k, i, cap.retrieve()[1]))
        q.put((k, None, None))
    q.put(None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.03)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--readers", type=int, default=3, help="parallel video decoders")
    ap.add_argument("--ball-only", action="store_true", help="weights with the single class ball")
    a = ap.parse_args()
    parts = a.out.with_suffix("")
    parts.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    runs = pd.read_csv(a.runs)
    todo = [(k, int(r.t0 * fps), int(r.t1 * fps)) for k, r in enumerate(runs.itertuples())]
    left = [s for s in todo if not (parts / f"{s[0]:03d}.parquet").exists()]
    total = sum(b - s for _, s, b in left) // a.every
    print(f"{len(left)} of {len(todo)} stretches left, {total} frames", flush=True)
    classes = {0: BALL} if a.ball_only else DET_MAP
    det = UltralyticsDetector(a.weights, class_map=classes, conf={BALL: a.conf}, imgsz=a.imgsz)
    q: queue.Queue = queue.Queue(maxsize=32)
    n_readers = min(a.readers, max(len(left), 1))
    for r in range(n_readers):
        args = (a.video, left[r::n_readers], q, a.every)
        threading.Thread(target=reader, args=args, daemon=True).start()
    rows: dict[int, list] = {k: [] for k, _, _ in left}
    open_readers, n, t0 = n_readers, 0, time.time()
    while open_readers:
        item = q.get()
        if item is None:
            open_readers -= 1
            continue
        k, i, img = item
        if i is None:
            cols = ["frame", "conf", "x0", "y0", "x1", "y1"]
            pd.DataFrame(rows.pop(k), columns=cols).to_parquet(parts / f"{k:03d}.parquet")
            print(f"stretch {k} done, {n}/{total} frames, {time.time() - t0:.0f} s", flush=True)
            continue
        d = det.detect(img)
        rows[k] += [
            (i, float(c), *map(float, b)) for b, c in zip(d.xyxy, d.confidence, strict=True)
        ]
        n += 1
    out = pd.concat([pd.read_parquet(p) for p in sorted(parts.glob("*.parquet"))])
    out.sort_values(["frame", "conf"]).to_parquet(a.out, index=False)
    print(f"{len(out)} candidates -> {a.out}")


if __name__ == "__main__":
    main()
