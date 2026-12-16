"""Set named court-keypoint labels to "outside" (not placed) in a local CVAT task.

    uv run --no-sync python scripts/kp_label_fix.py kp-g1 \
        --point g1_t01030_f030900.jpg:mid_near --everywhere left_3pt_join_far ...

For points flagged by kp_label_export.py's check that are cheaper to drop than to re-place.
An image may be given by its full name or a prefix ("g1_t01030"). The task's annotations
are saved to --backup first; nothing else in the task changes. --dry-run only prints.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from playread.config import load_yaml
from playread.cv.cvat import SKELETON, label_name_map
from playread.cv.cvat_client import CvatClient


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--point", nargs="*", default=[], help="image:point[,point...]")
    ap.add_argument("--everywhere", nargs="*", default=[], help="points to drop in every frame")
    ap.add_argument("--backup", type=Path, default=Path("data/interim/cvat_backup"))
    ap.add_argument("--config", default="kp_labelling")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = load_yaml(a.config)

    c = CvatClient.from_env()
    pid = next(p["id"] for p in c.get_all("projects") if p["name"] == cfg["cvat"]["project"])
    tid = c.task_by_name(pid, a.task)
    if tid is None:
        raise SystemExit(f"no task {a.task!r}")
    names = c.frame_names(tid)
    label_names = label_name_map(c.labels(pid))
    ann = c.get_annotations(tid)

    wanted: dict[int, set[str]] = {}
    for item in a.point:
        img, _, pts = item.partition(":")
        hits = [i for i, n in enumerate(names) if n.startswith(img)]
        if len(hits) != 1:
            raise SystemExit(f"{img!r} matches {len(hits)} frames")
        wanted.setdefault(hits[0], set()).update(pts.split(","))
    known = set(label_names.values())
    for p in {p for ps in wanted.values() for p in ps} | set(a.everywhere):
        if p not in known:
            raise SystemExit(f"unknown point {p!r}")

    changed, log = [], []
    for s in ann["shapes"]:
        if s["type"] != "skeleton" or label_names.get(s["label_id"]) != SKELETON:
            continue
        drop = wanted.get(s["frame"], set()) | set(a.everywhere)
        hit = False
        for e in s["elements"]:
            n = label_names[e["label_id"]]
            if n in drop and not e["outside"]:
                e["outside"] = True
                hit = True
                log.append(f"{names[s['frame']]}: {n}")
        if hit:
            changed.append(s)
    print("\n".join(log) or "nothing to change")
    if a.dry_run or not changed:
        return
    a.backup.mkdir(parents=True, exist_ok=True)
    bak = a.backup / f"{a.task}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    bak.write_text(json.dumps(ann), encoding="utf-8")
    c.update_shapes(tid, changed)
    print(f"{len(log)} points set outside in {len(changed)} frames (backup {bak})")


if __name__ == "__main__":
    main()
