"""Sample frames from one game and pre-label them for a labelling round.

    uv run --extra cv python scripts/prelabel_round.py --video data/raw/video/<id>/full.mp4 \
        --calib <keyframe calib json> [...] --tag g1 \
        --weights models/runs/det_public_v1/weights/best.pt \
        --out data/interim/labelling/round1/g1 --n-box 80 --n-kp 60

Box frames get detector boxes; keypoint frames get FIBA landmarks projected through the
camera-tracking homography. Writes images + prelabels.json per task, candidates.csv and a
preview contact sheet. Frames of different tasks never overlap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.config import load_yaml
from playread.cv.camera import CameraTracker
from playread.cv.detector import COCO_MAP, DET_MAP, PLAYER, UltralyticsDetector
from playread.cv.pipeline import BaselineConfig, get, load_calibration
from playread.cv.prelabel import (
    Candidate,
    boxes_from_detections,
    keypoint_prelabels,
    select_spread,
    view_of,
)
from playread.cv.shot_filter import cut_score, floor_ratio, hsv_hist


def read_at(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, img = cap.read()
    return img if ok else None


def keyframes_from(calibs: list[Path], spec):
    out = []
    for c in calibs:
        meta = json.loads(c.read_text(encoding="utf-8"))
        idx, H = load_calibration(c, spec)
        cap = cv2.VideoCapture(str(meta["video"]))
        img = read_at(cap, idx)
        cap.release()
        if img is None:
            raise SystemExit(f"cannot read keyframe {idx} of {meta['video']}")
        out.append((idx, img, H))
    return out


def scan(video: Path, cam: CameraTracker, det, spec, cfg, base, cand_dir: Path) -> pd.DataFrame:
    s = cfg["sampling"]
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    burst = int(s["burst_s"] * fps)
    rows = []
    for t in np.arange(s["step_s"], n / fps - 1, s["step_s"]):
        end = int(t * fps)
        cam.reset()
        cap.set(cv2.CAP_PROP_POS_FRAMES, end - burst)
        H, how, prev_hist, img = None, "lost", None, None
        for i in range(end - burst, end + 1):
            ok, img = cap.read()
            if not ok:
                break
            if (end - i) % s["burst_stride"]:
                continue
            hist = hsv_hist(img)
            if prev_hist is not None and cut_score(prev_hist, hist) > base.cut_threshold:
                cam.reset()
            prev_hist = hist
            H, how = cam.update(img)
        if img is None:
            continue
        d = det.detect(img)
        name = f"{cfg['tag']}_t{int(t):05d}_f{end:06d}.jpg"
        cv2.imwrite(str(cand_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        vx, vw = view_of(H, img.shape) if H is not None else (np.nan, np.nan)
        cls = d.data["class_name"]
        rows.append(
            dict(
                image=name,
                t=float(t),
                frame=end,
                how=how,
                view_x=vx,
                view_width_m=vw,
                floor=floor_ratio(img),
                n_players=int((cls == PLAYER).sum()),
                n_ball=int((cls == "ball").sum()),
                H=json.dumps(H.tolist()) if H is not None else "",
            )
        )
        if len(rows) % 50 == 0:
            print(f"  {len(rows)} candidates, t={t / 60:.0f} min", flush=True)
    cap.release()
    return pd.DataFrame(rows)


def choose(df: pd.DataFrame, cfg, n_box: int, n_kp: int):
    sel, smp = cfg["selection"], cfg["sampling"]
    w_lo, w_hi = sel["view_width_m"]
    ok = (
        (df.how != "lost")
        & (df.view_x.abs() <= sel["max_abs_view_x"])
        & df.view_width_m.between(w_lo, w_hi)
    )
    print(f"calibrated {int((df.how != 'lost').sum())}, plausible homography {int(ok.sum())}")
    calib = df[ok].copy()
    lo, hi = sel["view_x_bins"]
    side = np.where(calib.view_x < lo, "left", np.where(calib.view_x > hi, "right", "center"))
    zoom = np.where(calib.view_width_m < sel["zoom_width_m"], "zoom", "wide")
    calib["stratum"] = [f"{a}_{b}" for a, b in zip(side, zoom, strict=True)]
    kp = select_spread(
        [Candidate(r.t, r.frame, r.stratum) for r in calib.itertuples()], n_kp, smp["min_gap_s"]
    )
    kp_frames = {c.frame for c in kp}
    rest = calib[~calib.frame.isin(kp_frames)]
    n_other = round(n_box * sel["other_view_fraction"])
    other = df[
        (df.how == "lost")
        & (df.floor >= sel["other_view_min_floor"])
        & (df.n_players >= sel["other_view_min_people"])
    ]
    other_pick = select_spread(
        [Candidate(r.t, r.frame, "other", r.n_players) for r in other.itertuples()],
        n_other,
        smp["min_gap_s"],
    )
    main = [
        Candidate(r.t, r.frame, "ball" if r.n_ball else "noball", r.n_players)
        for r in rest.itertuples()
    ]
    box = select_spread(main, n_box - len(other_pick), smp["min_gap_s"] / 2) + other_pick
    return sorted(c.frame for c in box), sorted(kp_frames)


def write_task(df, frames, task_dir: Path, cand_dir: Path, kind: str, spec, base, det=None):
    img_dir = task_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for r in df[df.frame.isin(frames)].itertuples():
        src = cand_dir / r.image
        (img_dir / r.image).write_bytes(src.read_bytes())
        rec = {"image": r.image, "t": r.t, "frame": int(r.frame), "how": r.how}
        img = cv2.imread(str(src))
        if kind == "boxes":
            rec["boxes"] = boxes_from_detections(det.detect(img))
        else:
            H = np.array(json.loads(r.H))
            rec["keypoints"] = keypoint_prelabels(H, spec, img.shape, base.camera.ignore_boxes)
        recs.append(rec)
    (task_dir / "prelabels.json").write_text(json.dumps(recs, indent=1), encoding="utf-8")
    return recs


def contact_sheet(recs, task_dir: Path, kind: str, spec, n=12) -> None:
    tiles = []
    for rec in recs[:: max(1, len(recs) // n)][:n]:
        img = cv2.imread(str(task_dir / "images" / rec["image"]))
        if kind == "boxes":
            for b in rec["boxes"]:
                x0, y0, x1, y1 = map(int, b["xyxy"])
                col = {
                    "player": (255, 120, 60),
                    "ball": (0, 140, 255),
                    "referee": (40, 40, 230),
                    "rim": (80, 200, 40),
                }.get(b["cls"], (200, 200, 200))
                cv2.rectangle(img, (x0, y0), (x1, y1), col, 2)
        else:
            for _name, (u, v, vis) in rec["keypoints"].items():
                cv2.circle(img, (int(u), int(v)), 5, (0, 255, 255) if vis else (90, 90, 90), -1)
        cv2.putText(img, rec["image"], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(cv2.resize(img, (640, 360)))
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]
    cv2.imwrite(str(task_dir / "preview.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--calib", type=Path, nargs="+", required=True)
    ap.add_argument("--tag", required=True, help="short game tag used in image names, e.g. g1")
    ap.add_argument("--weights", required=True, help="detector for box pre-labels (our 4 classes)")
    ap.add_argument(
        "--scan-weights",
        default="models/yolo26m.pt",
        help="COCO detector used only to count people/balls while sampling",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-box", type=int, default=80)
    ap.add_argument("--n-kp", type=int, default=60)
    ap.add_argument("--spec", default="FIBA")
    ap.add_argument("--step-s", type=float, help="override sampling.step_s from the config")
    ap.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="candidate image names never to select (e.g. graphics wrongly mapped)",
    )
    ap.add_argument(
        "--other-view-fraction",
        type=float,
        help="override selection.other_view_fraction (0 = main camera only)",
    )
    ap.add_argument("--scan-only", action="store_true", help="stop after candidates.csv")
    ap.add_argument("--rescan", action="store_true", help="ignore an existing candidates.csv")
    a = ap.parse_args()
    cfg = load_yaml("prelabel") | {"tag": a.tag}
    if a.step_s:
        cfg["sampling"]["step_s"] = a.step_s
    if a.other_view_fraction is not None:
        cfg["selection"]["other_view_fraction"] = a.other_view_fraction
    base = BaselineConfig.load()
    spec = get(a.spec)
    cand_dir = a.out / "candidates"
    cand_csv = a.out / "candidates.csv"
    if cand_csv.exists() and not a.rescan:
        df = pd.read_csv(cand_csv, keep_default_na=False, na_values=[""])
        df["H"] = df["H"].fillna("")
    else:
        cand_dir.mkdir(parents=True, exist_ok=True)
        cam = CameraTracker(base.camera, keyframes_from(a.calib, spec))
        scan_det = UltralyticsDetector(a.scan_weights, class_map=dict(COCO_MAP), imgsz=1024)
        df = scan(a.video, cam, scan_det, spec, cfg, base, cand_dir)
        df.to_csv(cand_csv, index=False)
    df = df[~df["image"].isin(a.exclude)]
    print(df.how.value_counts().to_dict())
    if a.scan_only:
        return
    box_frames, kp_frames = choose(df, cfg, a.n_box, a.n_kp)
    dc = cfg["detector"]
    det = UltralyticsDetector(a.weights, class_map=DET_MAP, conf=dc["conf"], imgsz=dc["imgsz"])
    for kind, frames in (("boxes", box_frames), ("keypoints", kp_frames)):
        recs = write_task(df, frames, a.out / kind, cand_dir, kind, spec, base, det)
        contact_sheet(recs, a.out / kind, kind, spec)
        print(f"{kind}: {len(recs)} frames -> {a.out / kind}")


if __name__ == "__main__":
    main()
