"""Blank CVAT task (one job) with the test (val) frames of a keypoint task that are not
hand-labelled yet, so only those are labelled by hand from scratch.

    uv run --no-sync python scripts/kp_test_task.py --source kp-g1 \
        --images data/interim/labelling/kp_g1/images --task kp-g1-test

Val frames come from video time (configs/kp_labelling.yaml split), as in kp_label_export.py.
Frames that already have a skeleton in --source are skipped. No pre-labels are uploaded
(test frames are never pre-labelled). An existing task is never modified.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from playread.config import load_yaml
from playread.court.spec import FIBA
from playread.cv.cvat import label_name_map, project_labels, skeletons_from_shapes
from playread.cv.cvat_client import CvatClient
from playread.cv.kp_labelling import split_of


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="task the frames were sampled for")
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--config", default="kp_labelling")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    sp = cfg["split"]

    c = CvatClient.from_env()
    pid = c.project(cfg["cvat"]["project"], project_labels(FIBA))
    if c.task_by_name(pid, a.task) is not None:
        raise SystemExit(f"task {a.task} exists; not touching it")
    tid = c.task_by_name(pid, a.source)
    if tid is None:
        raise SystemExit(f"no task {a.source!r}")
    names = c.frame_names(tid)
    seg = next(iter(c.get_all("jobs", task_id=tid)))
    seg_size = seg["stop_frame"] - seg["start_frame"] + 1
    done, _ = skeletons_from_shapes(
        c.get_annotations(tid)["shapes"], names, label_name_map(c.labels(pid))
    )
    pick = []
    for i, n in enumerate(names):
        t = float(re.search(r"_t(\d+)_", n).group(1))
        if split_of(t, sp["block_s"], sp["val_every"]) == "val" and n not in done:
            pick.append(n)
            print(f"  {n}  ({a.source} frame {i}, job #{i // seg_size + 1} frame {i % seg_size})")
    print(f"{len(pick)} test frames to label ({len(done)} frames of {a.source} already labelled)")
    if a.dry_run or not pick:
        return
    new = c.create_task(pid, a.task, [a.images / n for n in pick], "Validation")
    print(f"task {a.task} (id {new}): {len(pick)} frames, one job, no pre-labels")
    print(f"open: {c.url}/tasks/{new}")


if __name__ == "__main__":
    main()
