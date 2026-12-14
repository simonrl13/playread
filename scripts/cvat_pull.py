"""Export a CVAT box task (local CVAT only) to a YOLO folder: images/ + labels/.

    uv run --extra cv python scripts/cvat_pull.py r1-g1-boxes \
        --images data/interim/labelling/round1/g1/boxes/images --out data/interim/datasets/nbb_r1_g1

Images are copied from the local folder they were uploaded from (nothing is downloaded).
"""

from __future__ import annotations

import argparse
import collections
import shutil
from pathlib import Path

import cv2

from playread.cv.cvat import boxes_to_yolo
from playread.cv.cvat_client import CvatClient


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--project", default="playread-nbb")
    a = ap.parse_args()
    c = CvatClient.from_env()
    pid = next(p["id"] for p in c.get_all("projects") if p["name"] == a.project)
    tid = c.task_by_name(pid, a.task)
    if tid is None:
        raise SystemExit(f"no task {a.task!r}")
    names = c.frame_names(tid)
    labels = {lab["id"]: lab["name"] for lab in c.labels(pid)}
    shapes = c.get_annotations(tid)["shapes"]
    h, w = cv2.imread(str(a.images / names[0])).shape[:2]
    lines = boxes_to_yolo(shapes, names, labels, (w, h))
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "labels").mkdir(parents=True, exist_ok=True)
    for n, ls in lines.items():
        shutil.copy2(a.images / n, a.out / "images" / n)
        (a.out / "labels" / (Path(n).stem + ".txt")).write_text(
            "\n".join(ls) + ("\n" if ls else "")
        )
    cnt = collections.Counter(labels[s["label_id"]] for s in shapes)
    src = collections.Counter(s["source"] for s in shapes)
    print(f"task {a.task} (id {tid}): {len(names)} images, boxes {dict(cnt)}, source {dict(src)}")


if __name__ == "__main__":
    main()
