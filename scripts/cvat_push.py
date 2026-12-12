"""Create a CVAT task from a pre-labelled folder and upload its pre-labels (local CVAT only).

    uv run --extra cv python scripts/cvat_push.py data/interim/labelling/round1/g1/boxes \
        --task r1-g1-boxes [--project playread-nbb --subset Train]

The folder holds images/ and prelabels.json (written by prelabel_round.py). Re-running with
an existing task name does nothing unless --replace-annotations is given (which overwrites
that task's annotations with the pre-labels: corrections would be lost).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playread.court.spec import FIBA
from playread.cv.cvat import SKELETON, project_labels, to_cvat_shapes
from playread.cv.cvat_client import CvatClient


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--task", required=True)
    ap.add_argument("--project", default="playread-nbb")
    ap.add_argument("--subset", default="Train", choices=["Train", "Validation", "Test"])
    ap.add_argument("--replace-annotations", action="store_true")
    a = ap.parse_args()
    recs = json.loads((a.folder / "prelabels.json").read_text(encoding="utf-8"))
    images = sorted((a.folder / "images").glob("*.jpg"))
    c = CvatClient.from_env()
    pid = c.project(a.project, project_labels(FIBA))
    labels = c.labels(pid)
    top = {lab["name"]: lab["id"] for lab in labels if lab.get("parent_id") is None}
    sk = next(lab for lab in labels if lab["name"] == SKELETON and lab.get("parent_id") is None)
    sub = {s["name"]: s["id"] for s in sk["sublabels"]}
    tid = c.task_by_name(pid, a.task)
    if tid is not None and not a.replace_annotations:
        print(f"task {a.task} exists (id {tid}); not touching it")
        return
    if tid is None:
        tid = c.create_task(pid, a.task, images, a.subset)
    frame_of = {name: i for i, name in enumerate(c.frame_names(tid))}
    shapes = to_cvat_shapes(recs, frame_of, top, sub)
    c.put_shapes(tid, shapes)
    got = c.get_annotations(tid)
    print(f"task {a.task} id {tid}: {len(frame_of)} frames, {len(got['shapes'])} shapes uploaded")
    print(f"open: {c.url}/tasks/{tid}")


if __name__ == "__main__":
    main()
