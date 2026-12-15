"""Check the meaning of the 33 court keypoints against the labelled frames.

    uv run python scripts/check_keypoint_layout.py --src data/raw/roboflow/<court export>

For each frame, a homography is fitted (NBA court, RANSAC) from the points whose meaning is
unambiguous (corners, key, free-throw line, center line, 3-pt baseline points). Every other
labelled point is then mapped to the court; the median position per index shows what it is.
It also reports how well the unambiguous points fit an NBA vs a FIBA court.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from playread.court.keypoints import (
    ROBOFLOW_COURT_33,
    court_error_m,
    fit_keypoint_homography,
    image_to_court,
    keypoint_court_positions,
)
from playread.court.spec import FIBA, NBA
from playread.cv.datasets import read_yolo_pose_labels

TRUSTED = [0, 1, 2, 3, 4, 5, 9, 10, 11, 15, 16, 17, 21, 22, 23, 27, 28, 29, 30, 31, 32]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    a = ap.parse_args()
    names_trusted = tuple(n if i in TRUSTED else None for i, n in enumerate(ROBOFLOW_COURT_33))
    per_idx: dict[int, list] = {i: [] for i in range(33)}
    resid = {"NBA": [], "FIBA": []}
    n_frames = n_fit = 0
    for img in sorted(a.src.glob("*/images/*")):
        lab = img.parent.parent / "labels" / (img.stem + ".txt")
        if not lab.exists():
            continue
        w, h = Image.open(img).size
        for obj in read_yolo_pose_labels(lab, w, h):
            n_frames += 1
            for spec in (NBA, FIBA):
                fh = fit_keypoint_homography(obj["kpts"], spec, names=names_trusted)
                if fh.H is None:
                    continue
                e = court_error_m(fh.H, obj["kpts"], spec, names=names_trusted)
                resid[spec.name].append(np.median(e))
                if spec is NBA:
                    n_fit += 1
                    ok = np.isfinite(obj["kpts"]).all(1)
                    for i in np.flatnonzero(ok):
                        per_idx[i].append(image_to_court(fh.H, obj["kpts"][i : i + 1])[0])
    print(f"objects {n_frames}, NBA fits from trusted points {n_fit}")
    for s, r in resid.items():
        r = np.array(r)
        print(
            f"{s}: median per-frame fit residual {np.median(r):.3f} m "
            f"(p90 {np.quantile(r, 0.9):.3f}), n={len(r)}"
        )
    nba = keypoint_court_positions(NBA)
    fiba = keypoint_court_positions(FIBA)
    print("\n| idx | name | n | median court x, y (m, NBA fit) | NBA landmark | FIBA landmark |")
    print("|---|---|---|---|---|---|")
    for i in range(33):
        p = np.array(per_idx[i])
        if len(p) == 0:
            continue
        mx, my = np.median(p, axis=0)
        fmt = lambda q: "–" if not np.isfinite(q).all() else f"{q[0]:.2f}, {q[1]:.2f}"  # noqa: E731
        print(
            f"| {i} | {ROBOFLOW_COURT_33[i]} | {len(p)} | {mx:.2f}, {my:.2f} "
            f"| {fmt(nba[i])} | {fmt(fiba[i])} |"
        )


if __name__ == "__main__":
    main()
