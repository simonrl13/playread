"""Export a labelled court-keypoint task from the local CVAT to a YOLO pose dataset in the
33-point layout of the court-keypoint model, with a label check per frame.

    uv run --no-sync python scripts/kp_label_export.py kp-g1 \
        --images data/interim/labelling/kp_g1/images --out data/interim/datasets/nbb_kp_g1

Writes, under --out:
- train/ and valid/ (images stretched to export.stretch, YOLO pose labels) and data.yaml;
- points_fiba.json: every labelled point by FIBA name, in original pixels (all 33 CVAT
  points, including the ones the model has no slot for);
- qa.csv: per frame, labelled points, fit residuals, points off the fit, plausibility.
Frames without a skeleton (not labelled yet) are left out. Frames flagged by the check are
exported too: look at qa.csv and fix them in CVAT, then export again.
The split comes from video time (configs/kp_labelling.yaml), so re-exports keep it stable;
--all-val puts every frame in valid/ (tasks made of test frames only, such as kp-g2-test).
Images are read from the local folder they were uploaded from; nothing is downloaded.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import pandas as pd
import yaml

from playread.config import load_yaml
from playread.court.keypoints import ROBOFLOW_COURT_33
from playread.court.spec import FIBA
from playread.cv.cvat import label_name_map, skeletons_from_shapes
from playread.cv.cvat_client import CvatClient
from playread.cv.kp_labelling import (
    court_bbox,
    keypoint_bbox,
    label_qa,
    split_of,
    to_model_layout,
    yolo_pose_line,
)

# Mirror pairs of the model layout (same as the public dataset's data.yaml).
FLIP_IDX = [27, 28, 29, 30, 31, 32, 26, 24, 25, 21, 22, 23, 18, 19, 20, 15, 16, 17]
FLIP_IDX += [12, 13, 14, 9, 10, 11, 7, 8, 6, 0, 1, 2, 3, 4, 5]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--all-val", action="store_true", help="every frame is a test frame")
    ap.add_argument("--config", default="kp_labelling")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    ex, sp = cfg["export"], cfg["split"]

    c = CvatClient.from_env()
    pid = next(p["id"] for p in c.get_all("projects") if p["name"] == cfg["cvat"]["project"])
    tid = c.task_by_name(pid, a.task)
    if tid is None:
        raise SystemExit(f"no task {a.task!r}")
    names = c.frame_names(tid)
    label_names = label_name_map(c.labels(pid))
    ann = c.get_annotations(tid)
    if ann.get("tracks"):
        print(f"warning: {len(ann['tracks'])} tracks ignored (draw skeletons as shapes)")
    skel, count = skeletons_from_shapes(ann["shapes"], names, label_names)

    S = ex["stretch"]
    for split in ("train", "valid"):
        for sub in ("images", "labels"):
            d = a.out / split / sub
            d.mkdir(parents=True, exist_ok=True)
            for old in d.iterdir():  # this script's own output from an earlier export
                old.unlink()

    qa_rows, fiba = [], {}
    for name in names:
        pts = skel.get(name)
        if pts is None:
            continue
        fiba[name] = {"points": pts}  # as labelled, ignored points included
        pts = {k: v for k, v in pts.items() if k not in set(ex.get("ignore", []))}
        img = cv2.imread(str(a.images / name))
        h, w = img.shape[:2]
        q = label_qa(pts, FIBA, (w, h), ex["residual_px"], ex["min_points"], ex["border_px"])
        t_s = float(re.search(r"_t(\d+)_", name).group(1))
        split = "val" if a.all_val else split_of(t_s, sp["block_s"], sp["val_every"])
        status = "too_few_points" if q.n_points < ex["min_points"] else ("ok" if q.ok else "check")
        qa_rows.append(
            {
                "image": name,
                "split": split,
                "status": status,
                "n_points": q.n_points,
                "rmse_px": round(q.rmse_px, 2),
                "max_px": round(q.max_px, 2),
                "worst": q.worst,
                "off_fit": " ".join(q.outliers),
                "plausible_view": q.plausible,
                "on_border": " ".join(q.on_border),
                "skeletons": count[name],
            }
        )
        fiba[name] = {"split": split, "t": t_s, "size": [w, h]} | fiba[name]
        if status == "too_few_points":
            continue
        kp = to_model_layout(pts)
        box = (court_bbox(q.H, FIBA, (w, h)) if q.H is not None else None) or keypoint_bbox(
            kp, (w, h)
        )
        d = a.out / ("valid" if split == "val" else "train")
        cv2.imwrite(str(d / "images" / name), cv2.resize(img, (S, S)) if S else img)
        (d / "labels" / (Path(name).stem + ".txt")).write_text(
            yolo_pose_line(kp, box, (w, h)) + "\n", encoding="utf-8"
        )

    (a.out / "points_fiba.json").write_text(json.dumps(fiba, indent=1), encoding="utf-8")
    qa = pd.DataFrame(qa_rows)
    qa.to_csv(a.out / "qa.csv", index=False)
    data = {
        "path": str(a.out.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "kpt_shape": [len(ROBOFLOW_COURT_33), 3],
        "flip_idx": FLIP_IDX,
        "names": {0: "court"},
    }
    (a.out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    print(f"task {a.task} (id {tid}): {len(names)} frames, {len(qa)} with a court skeleton")
    if len(qa):
        print(qa.groupby(["split", "status"]).size().to_string())
        bad = qa[(qa["status"] != "ok") | (qa["skeletons"] > 1)]
        for r in bad.itertuples():
            why = []
            if r.off_fit:
                why.append(f"off the fit: {r.off_fit}")
            if r.status == "check" and not r.plausible_view:
                why.append("not a main-camera view: left/right or far/near swapped?")
            if r.on_border:
                why.append(f"on the image border: {r.on_border}")
            if r.status == "too_few_points":
                why.append(f"{r.n_points} points (< {ex['min_points']}), not exported")
            if r.skeletons > 1:
                why.append(f"{r.skeletons} skeletons, first kept")
            print(f"  {r.image}: {'; '.join(why) or 'fit failed (points on one line?)'}")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
