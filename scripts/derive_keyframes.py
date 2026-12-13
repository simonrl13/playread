"""Derive extra camera keyframes from a hand-calibrated one by tracking the camera through a
stretch of broadcast (key match + frame-to-frame chaining at full rate).

    uv run --extra cv python scripts/derive_keyframes.py --video data/raw/video/<id>/full.mp4 \
        --calib data/interim/cv/<id>/calib_<frame>.json --start 1500 --minutes 6 \
        --out data/interim/cv/<id>

Picks a few frames per camera view (left / center / right of the court), shortly after a
direct keyframe match (little chaining drift), writes them as {frame, H} calibration JSONs
and an overlay contact sheet. **Check the sheet by eye** and delete bad keyframes before
using them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from playread.court.homography import court_polylines, project
from playread.cv.camera import CameraTracker
from playread.cv.pipeline import BaselineConfig, get, load_calibration
from playread.cv.prelabel import view_of
from playread.cv.shot_filter import cut_score, hsv_hist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--calib", type=Path, nargs="+", required=True)
    ap.add_argument("--start", type=float, required=True, help="seconds")
    ap.add_argument("--minutes", type=float, default=6.0)
    ap.add_argument("--stride", type=int, default=0, help="frame step (default: ~30 fps)")
    ap.add_argument("--per-view", type=int, default=2)
    ap.add_argument("--max-chain", type=int, default=45)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    spec, base = get("FIBA"), BaselineConfig.load()
    keys = []
    for c in a.calib:
        meta = json.loads(c.read_text(encoding="utf-8"))
        idx, H = load_calibration(c, spec)
        cap = cv2.VideoCapture(str(meta["video"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        cap.release()
        keys.append((idx, img, H))
    cam = CameraTracker(base.camera, keys)
    v = cv2.VideoCapture(str(a.video))
    fps = v.get(cv2.CAP_PROP_FPS)
    stride = a.stride or max(1, round(fps / 30))
    start = int(a.start * fps)
    v.set(cv2.CAP_PROP_POS_FRAMES, start)
    prev, rows, since_key = None, [], 0
    for i in range(start, start + int(a.minutes * 60 * fps)):
        ok = v.grab()
        if not ok:
            break
        if (i - start) % stride:
            continue
        _, img = v.retrieve()
        h = hsv_hist(img)
        if prev is not None and cut_score(prev, h) > base.cut_threshold:
            cam.reset()
        prev = h
        H, how = cam.update(img)
        since_key = 0 if how == "key" else since_key + 1
        if H is not None and how == "chain" and 5 <= since_key <= a.max_chain:
            vx, vw = view_of(H, img.shape)
            if abs(vx) <= 16 and 10 <= vw <= 40:
                rows.append((i, vx, vw, H))
    print(f"{len(rows)} usable chained frames")
    a.out.mkdir(parents=True, exist_ok=True)
    picks = []
    for lo, hi, name in ((-16, -6, "left"), (-3, 3, "center"), (6, 16, "right")):
        cand = [r for r in rows if lo <= r[1] < hi]
        if not cand:
            print(f"no {name} view found")
            continue
        sel = [cand[int(j)] for j in np.linspace(0, len(cand) - 1, a.per_view)]
        picks += [(name, *r) for r in sel]
    tiles = []
    polys = court_polylines(spec)
    for name, f, vx, vw, H in picks:
        out = a.out / f"key_{f}.json"
        meta = {
            "video": str(a.video).replace("\\", "/"),
            "frame": int(f),
            "spec": "FIBA",
            "note": f"{name} view (view_x {vx:.1f} m, width {vw:.1f} m); H by camera tracking "
            f"from {', '.join(c.name for c in a.calib)}",
            "H": H.tolist(),
        }
        out.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        v.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = v.read()
        for pl in polys:
            cv2.polylines(img, [project(H, pl).astype(np.int32)], False, (0, 255, 0), 2)
        cv2.putText(img, f"{out.name} {name}", (10, 40), 0, 1, (0, 255, 255), 2)
        tiles.append(cv2.resize(img, (640, 360)))
    if tiles:
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(str(a.out / "derived_keys.jpg"), sheet)
    print(f"wrote {len(picks)} keyframes -> {a.out}")


if __name__ == "__main__":
    main()
