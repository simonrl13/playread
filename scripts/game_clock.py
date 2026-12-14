"""Read the game clock off the scorebug through a whole video: clock-running ("live") runs and
game time.

    uv run python scripts/game_clock.py --video data/raw/video/<id>/full.mp4 \
        --templates data/interim/cv/clock/templates.npz --out data/interim/cv/<id>/clock

Writes reads.parquet (t, clock, period, running, game_t), runs.csv and summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import pandas as pd

from playread.cv.scoreboard import (
    ClockConfig,
    game_time,
    load_templates,
    read_clock,
    read_period,
    running_segments,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--templates", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--from-reads", action="store_true", help="reuse out/reads.parquet")
    a = ap.parse_args()
    cfg, tpl = ClockConfig(), load_templates(a.templates)
    if a.from_reads:
        reads = pd.read_parquet(a.out / "reads.parquet")[["frame", "t", "clock", "period"]]
        fps = reads["frame"].iloc[1] / reads["t"].iloc[1]
        finish(a, cfg, reads, int(reads["frame"].iloc[-1]) + 1, fps)
        return
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    every = max(1, int(round(fps / cfg.sample_hz)))
    rows, i = [], 0
    while cap.grab():
        if i % every == 0:
            _, img = cap.retrieve()
            rows.append(
                dict(
                    frame=i,
                    t=i / fps,
                    clock=read_clock(img, tpl, cfg),
                    period=read_period(img, tpl, cfg),
                )
            )
            if len(rows) % 2000 == 0:
                print(f"  t={i / fps:.0f}s", flush=True)
        i += 1
    cap.release()
    finish(a, cfg, pd.DataFrame(rows), i, fps)


def finish(a, cfg: ClockConfig, reads: pd.DataFrame, i: int, fps: float) -> None:
    reads["clock"] = reads["clock"].astype(float)
    reads, runs = running_segments(reads, cfg)
    reads["game_t"] = game_time(reads["t"].to_numpy(), runs, cfg)
    # self-consistency: inside running runs, reads vs the run's linear clock
    dev = []
    for r in runs.itertuples():
        m = reads["t"].between(r.t0, r.t1) & reads["clock"].notna()
        pred = r.clock0 - (reads.loc[m, "t"] - r.t0)
        dev.append((reads.loc[m, "clock"] - pred).abs())
    dev = pd.concat(dev) if dev else pd.Series(dtype=float)
    summary = dict(
        video=a.video,
        duration_s=round(i / fps, 1),
        reads=len(reads),
        readable_share=round(float(reads["clock"].notna().mean()), 3),
        period_read_share=round(float(reads["period"].notna().mean()), 3),
        running_share=round(float(reads["running"].mean()), 3),
        running_s=round(float((runs["t1"] - runs["t0"]).sum()), 1) if len(runs) else 0.0,
        runs=len(runs),
        periods_seen=sorted(int(p) for p in reads["period"].dropna().unique()),
        within_run_abs_dev_p50=round(float(dev.median()), 2) if len(dev) else None,
        within_run_abs_dev_p95=round(float(dev.quantile(0.95)), 2) if len(dev) else None,
        within_run_dev_gt_1s=round(float((dev > 1.0).mean()), 4) if len(dev) else None,
    )
    a.out.mkdir(parents=True, exist_ok=True)
    reads.to_parquet(a.out / "reads.parquet")
    runs.to_csv(a.out / "runs.csv", index=False)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
