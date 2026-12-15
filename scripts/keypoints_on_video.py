"""Court-keypoint model on broadcast video: fit rate, agreement with the camera tracker, overlays.

    uv run --extra cv python scripts/keypoints_on_video.py --video data/raw/video/<id>/full.mp4 \
        --cache data/interim/cv/<id>/full_r1/cache \
        --weights models/runs/court_kp_v1/weights/best.pt --n 200 --out data/interim/eval/kp_<id>

Samples `--n` processed frames (seeded), predicts the 33 keypoints (frame stretched to 576x576
like the training data), fits a FIBA homography and compares it with the camera tracker's
homography for the same frame: the distance in meters between the court positions the two
give each detected player's feet. Neither homography is ground truth, so this is agreement,
not accuracy. Writes overlays (keypoint model green, camera tracker red) for an eye check.
Use training games only (g1, g2): test games are not used for tuning.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.court.homography import court_polylines, project
from playread.court.keypoints import court_agreement_m, fit_keypoint_homography, image_to_court
from playread.court.spec import get_spec
from playread.cv.detector import UltralyticsKeypoints


def draw(img, H, spec, color):
    for line in court_polylines(spec):
        p = project(H, line)
        if np.isfinite(p).all() and np.abs(p).max() < 1e5:
            cv2.polylines(img, [p.astype(np.int32)], False, color, 2, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--spec", default="FIBA")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--overlays", type=int, default=24, help="how many overlays to save")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    spec = get_spec(a.spec)
    frames = pd.read_parquet(a.cache / "frames.parquet")
    dets = pd.read_parquet(a.cache / "dets.parquet", columns=["frame", "cls", "x0", "y1", "x1"])
    dets = dets[dets["cls"] == "player"]
    feet_of = {
        f: np.c_[(g["x0"] + g["x1"]) / 2, g["y1"]] for f, g in dets.groupby("frame", sort=False)
    }
    rng = np.random.default_rng(a.seed)
    sample = frames.iloc[
        np.sort(rng.choice(len(frames), size=min(a.n, len(frames)), replace=False))
    ]
    model = UltralyticsKeypoints(a.weights, conf=0.25, imgsz=576, stretch=576)
    cap = cv2.VideoCapture(str(a.video))
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, r in enumerate(sample.itertuples()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame))
        ok, img = cap.read()
        if not ok:
            continue
        kp, conf = model.court_keypoints(img)
        fh = fit_keypoint_homography(
            kp, spec, conf=conf, min_conf=a.min_conf, image_size=(img.shape[1], img.shape[0])
        )
        H_cam = None if r.H is None else np.asarray(r.H, float).reshape(3, 3)
        feet = feet_of.get(r.frame, np.empty((0, 2)))
        agree = (
            court_agreement_m(fh.H, H_cam, feet)
            if fh.H is not None and H_cam is not None
            else np.empty(0)
        )
        mid = np.array([[img.shape[1] / 2, img.shape[0] / 2]])
        H_view = fh.H if fh.H is not None else H_cam
        view_x = float(image_to_court(H_view, mid)[0, 0]) if H_view is not None else np.nan
        cam_x = float(image_to_court(H_cam, mid)[0, 0]) if H_cam is not None else np.nan
        rows.append(
            {
                "frame": int(r.frame),
                "view_x": view_x,  # court x of the image center (keypoint H, else camera H)
                "camera_view_x": cam_x,
                "camera": r.how,
                "n_kpts": int((conf >= a.min_conf).sum()),
                "kp_fit": fh.H is not None,
                "kp_inliers": fh.n_inliers,
                "kp_rmse_px": fh.rmse_px,
                "n_feet": len(agree),
                "agree_median_m": float(np.median(agree)) if len(agree) else np.nan,
            }
        )
        if k < a.overlays:
            vis = img.copy()
            if H_cam is not None:
                draw(vis, H_cam, spec, (0, 0, 255))
            if fh.H is not None:
                draw(vis, fh.H, spec, (0, 255, 0))
            for (u, v), c in zip(kp, conf, strict=True):
                if c >= a.min_conf:
                    cv2.circle(vis, (int(u), int(v)), 4, (0, 255, 255), -1)
            cv2.imwrite(str(a.out / f"overlay_{int(r.frame)}.jpg"), vis)
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "frames.csv", index=False)
    both = df[df["kp_fit"] & (df["camera"] != "lost") & (df["n_feet"] > 0)]
    s = {
        "frames": len(df),
        "kp_fit_rate": float(df["kp_fit"].mean()),
        "kp_fit_rate_camera_lost": float(df.loc[df["camera"] == "lost", "kp_fit"].mean())
        if (df["camera"] == "lost").any()
        else None,
        "camera_mapped_rate": float((df["camera"] != "lost").mean()),
        "frames_compared": len(both),
        "agree_median_m": float(both["agree_median_m"].median()) if len(both) else None,
        "agree_p90_m": float(both["agree_median_m"].quantile(0.9)) if len(both) else None,
        "agree_lt_1m": float((both["agree_median_m"] < 1).mean()) if len(both) else None,
    }
    for side, g in (("left", df[df["view_x"] < 0]), ("right", df[df["view_x"] >= 0])):
        gb = g[g["kp_fit"] & (g["camera"] != "lost") & (g["n_feet"] > 0)]
        s[f"{side}_view"] = {
            "frames": len(g),
            "kp_fit_rate": float(g["kp_fit"].mean()) if len(g) else None,
            "agree_median_m": float(gb["agree_median_m"].median()) if len(gb) else None,
            "agree_lt_1m": float((gb["agree_median_m"] < 1).mean()) if len(gb) else None,
        }
    print(json.dumps(s, indent=1))
    (a.out / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
