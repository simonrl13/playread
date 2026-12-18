"""Camera keyframes for a new game from the court-keypoint model (no hand calibration).

    uv run --no-sync python scripts/kp_keyframes.py --video data/raw/video/<id>/full.mp4 \
        --runs data/interim/cv/<id>/clock/runs.csv \
        --weights models/runs/court_kp_g1_snap_long/weights/best.pt --out data/interim/cv/<id>

Runs the keypoint model on --n frames spread over the live stretches, fits a homography per
frame (playread.court.keypoints) and keeps, per view (left / center / right), the --per-view
frames with the most inliers and the lowest error. Writes key_<frame>.json ({frame, H}, the
format scripts/cv_track.py --calib reads) and kp_keys.jpg with the court lines drawn on.
**Check the sheet by eye** before tracking. The keyframes only seed the camera tracker of the
first pass; scripts/kp_calibrate.py then replaces every frame's homography anyway.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.court.homography import court_polylines, project
from playread.court.keypoints import fit_keypoint_homography
from playread.court.spec import get_spec
from playread.cv.detector import UltralyticsKeypoints
from playread.cv.prelabel import view_of

VIEWS = ((-16, -6, "left"), (-3, 3, "center"), (6, 16, "right"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--per-view", type=int, default=2)
    ap.add_argument("--min-inliers", type=int, default=8)
    ap.add_argument("--max-rmse", type=float, default=6.0, help="pixels")
    a = ap.parse_args()
    spec = get_spec("FIBA")
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    runs = pd.read_csv(a.runs)
    live = np.concatenate([np.arange(int(r.t0 * fps), int(r.t1 * fps)) for r in runs.itertuples()])
    frames = np.sort(np.random.default_rng(0).choice(live, min(a.n, len(live)), replace=False))
    model = UltralyticsKeypoints(a.weights, conf=0.25, imgsz=576, stretch=576)
    rows = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if not ok:
            continue
        kp, c = model.court_keypoints(img)
        size = (img.shape[1], img.shape[0])
        fit = fit_keypoint_homography(kp, spec, conf=c, image_size=size)
        if fit.H is None or fit.n_inliers < a.min_inliers or fit.rmse_px > a.max_rmse:
            continue
        vx, vw = view_of(fit.H, img.shape)
        if abs(vx) <= 16 and 10 <= vw <= 40:
            rows.append((int(f), vx, vw, fit.n_inliers, fit.rmse_px, fit.H))
    print(f"{len(rows)} of {len(frames)} frames fit well")
    picks = []
    for lo, hi, name in VIEWS:
        cand = sorted((r for r in rows if lo <= r[1] < hi), key=lambda r: (-r[3], r[4]))
        if not cand:
            print(f"no {name} view found")
        picks += [(name, *r) for r in cand[: a.per_view]]
    a.out.mkdir(parents=True, exist_ok=True)
    tiles, polys = [], court_polylines(spec)
    for name, f, vx, vw, n_in, err, H in picks:
        out = a.out / f"key_{f}.json"
        meta = {
            "video": str(a.video).replace("\\", "/"),
            "frame": f,
            "spec": "FIBA",
            "note": f"{name} view (view_x {vx:.1f} m, width {vw:.1f} m); H from the court-keypoint"
            f" model {a.weights} ({n_in} inliers, {err:.1f} px)",
            "H": np.asarray(H).tolist(),
        }
        out.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        for pl in polys:
            cv2.polylines(img, [project(H, pl).astype(np.int32)], False, (0, 255, 0), 2)
        cv2.putText(img, f"{out.name} {name}", (10, 40), 0, 1, (0, 255, 255), 2)
        tiles.append(cv2.resize(img, (640, 360)))
    if tiles:
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(str(a.out / "kp_keys.jpg"), sheet)
    print(f"wrote {len(picks)} keyframes -> {a.out}")


if __name__ == "__main__":
    main()
