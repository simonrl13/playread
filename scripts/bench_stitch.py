"""Stitching benchmark on simulated CV tracks from SportVU ground truth (no video, no labels).

    uv run python scripts/bench_stitch.py --tracking data/interim/0021500492_tracking.parquet \
        --period 1 --seeds 0 1 2

Clean SportVU positions are cut into 15 s "camera segments" (the CV median is ~16 s), degraded
by `tracking/simulate.py` (misses when players overlap, random misses, noise, a new id after a
miss, id swaps between close teammates), then stitched with `tracking/stitch.py`. IDF1 / ID
switches are computed per segment-prefixed id (CV ids never cross a cut), with a match
radius of 1 m. Synthetic: it scores the stitcher under the stated failure rates, nothing more.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from playread.tracking.mot_eval import mot_metrics
from playread.tracking.simulate import SimConfig, simulate_tracker
from playread.tracking.stitch import StitchConfig, stitch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking", type=Path, required=True)
    ap.add_argument("--period", type=int, default=1)
    ap.add_argument("--segment-s", type=float, default=15.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--p-occluded", type=float, nargs="+", default=[0.3, 0.6])
    ap.add_argument("--radius", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    tf = pd.read_parquet(a.tracking)
    tf = tf[(tf["entity_id"] != "ball") & (tf["period"] == a.period)]
    tf = tf[["frame", "t", "entity_id", "team_id", "x", "y"]].dropna(subset=["x", "y"])
    seg_of = lambda t: np.floor((t - tf["t"].min()) / a.segment_s).astype(int)  # noqa: E731
    minutes = (tf["t"].max() - tf["t"].min()) / 60
    scfg = StitchConfig()
    rows = []
    for p_occ in a.p_occluded:
        cfg = replace(SimConfig(), p_miss_occluded=p_occ)
        for seed in a.seeds:
            sim = simulate_tracker(tf, cfg, seed=seed)
            sim["seg_id"] = seg_of(sim["t"])
            frames = set(sim["frame"])
            gt = tf[tf["frame"].isin(frames)]
            gt = pd.DataFrame(
                {
                    "frame": gt["frame"],
                    "id": seg_of(gt["t"]).astype(str) + "_" + gt["entity_id"].astype(str),
                    "x": gt["x"],
                    "y": gt["y"],
                }
            )
            raw = sim.assign(id=sim["seg_id"].astype(str) + "_" + sim["track_id"].astype(str))
            st = stitch(sim, scfg)
            st = st[st["stitched_id"].notna()].rename(columns={"stitched_id": "id"})
            for name, pred in (("raw", raw), ("stitched", st)):
                m = mot_metrics(gt, pred[["frame", "id", "x", "y"]], mode="dist", thr=a.radius)
                rows.append(
                    dict(
                        p_occluded=p_occ,
                        seed=seed,
                        tracks=name,
                        idf1=m["idf1"],
                        mota=m["mota"],
                        id_switches_per_min=m["id_switches"] / minutes,
                        pred_ids_per_gt_id=m["pred_ids"] / m["gt_ids"],
                    )
                )
            print(f"p_occ={p_occ} seed={seed} done", flush=True)
    df = pd.DataFrame(rows)
    summary = df.groupby(["p_occluded", "tracks"]).agg(["mean", "std"]).drop(columns="seed")
    print(f"\n{minutes:.1f} min of period {a.period}, seeds {a.seeds}, radius {a.radius} m")
    print(summary.round(3).to_string())
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps(
                {
                    "sim": asdict(SimConfig()),
                    "stitch": asdict(scfg),
                    "minutes": minutes,
                    "rows": rows,
                },
                indent=1,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
