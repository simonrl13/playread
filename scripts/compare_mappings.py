"""Gate for a new court mapping: is it at least as complete and as steady as the old one?

    uv run --extra cv python scripts/compare_mappings.py --old data/interim/cv/<id>/full_r1/cache \
        --new data/interim/cv/<id>/full_kp2/cache --out data/interim/eval/remap_<id>.json

Both caches must hold the same detections. Thresholds: configs/remap_gate.yaml.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from playread.config import load_config
from playread.court.spec import get_spec
from playread.tracking.jitter import GateConfig, compare


def load(cache: Path):
    frames = pd.read_parquet(cache / "frames.parquet").sort_values("frame")
    return frames.reset_index(drop=True), pd.read_parquet(cache / "dets.parquet")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--spec", default="FIBA")
    ap.add_argument("--cut-threshold", type=float, default=0.5)
    a = ap.parse_args()
    old, new = load(a.old), load(a.new)
    if not old[1][["frame", "x0", "y1"]].equals(new[1][["frame", "x0", "y1"]]):
        raise SystemExit("the two caches don't hold the same detections")
    r = compare(old, new, get_spec(a.spec), a.cut_threshold, load_config(GateConfig, "remap_gate"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
