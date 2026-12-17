"""Save small crops of the scorebug (shot clock, both scores) during live play, so the
readers can be developed and re-run without decoding the video again.

    uv run --no-sync python scripts/bug_crops.py --video data/raw/video/<id>/full.mp4 \
        --runs data/interim/cv/<id>/clock/runs.csv --out data/interim/cv/<id>/clock/bug_crops.npz

Live play = the clock-running stretches (scripts/game_clock.py) plus --pad seconds each side:
a basket often stops the clock and the score changes just after. Boxes: configs/scorebug.yaml.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.config import load_yaml


def merged(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def read_span(video: str, t0: float, t1: float, hz: float, boxes: dict) -> tuple:
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    every = max(1, round(fps / hz))
    first = int(np.ceil(max(t0, 0) * fps / every)) * every
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames, crops = [], {k: [] for k in boxes}
    for i in range(first, int(t1 * fps) + 1):
        if not cap.grab():
            break
        if (i - first) % every:
            continue
        _, img = cap.retrieve()
        frames.append(i)
        for k, (x0, y0, x1, y1) in boxes.items():
            crops[k].append(img[y0:y1, x0:x1].copy())
    cap.release()
    return frames, crops, fps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--pad", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default="scorebug")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    runs = pd.read_csv(a.runs)
    spans = merged([(r.t0 - a.pad, r.t1 + a.pad) for r in runs.itertuples()])
    print(f"{len(spans)} stretches, {sum(b - t for t, b in spans):.0f} s", flush=True)
    n = len(spans)
    with ProcessPoolExecutor(a.workers) as pool:
        parts = list(
            pool.map(
                read_span,
                [a.video] * n,
                [s[0] for s in spans],
                [s[1] for s in spans],
                [cfg["sample_hz"]] * n,
                [cfg["boxes"]] * n,
            )
        )
    frames = np.concatenate([np.array(p[0], int) for p in parts])
    crops = {k: np.concatenate([np.array(p[1][k]) for p in parts if p[0]]) for k in cfg["boxes"]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, frame=frames, fps=parts[0][2], **crops)
    print(f"{len(frames)} samples -> {a.out}")


if __name__ == "__main__":
    main()
