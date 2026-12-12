"""Phase 2 baseline on a video clip: pretrained detector + hand-calibrated keyframes.

    uv run --extra cv python scripts/cv_baseline.py \\
        --video data/raw/video/UsTsqgeUGyI/clip_135_225.mp4 \\
        --calib data/interim/cv/UsTsqgeUGyI/calib_1080.json --out data/interim/cv/UsTsqgeUGyI

Writes (all gitignored): annotated.mp4, tracking.parquet (TrackingFrame, source="cv"),
topdown.gif (longest calibrated segment), stats.json. Footage stays local (see SECURITY.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from playread.court import FIBA
from playread.cv import pipeline
from playread.report.animate import TeamStyle, animate_frames


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--calib", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default="cv_baseline")
    ap.add_argument("--game-id", default="nbb_clip")
    args = ap.parse_args(argv)

    cfg = pipeline.BaselineConfig.load(args.config)
    fps = cv2.VideoCapture(str(args.video)).get(cv2.CAP_PROP_FPS) or 30
    recs = pipeline.pass1(args.video, args.calib, FIBA, cfg)
    teams = pipeline.assign_teams(recs, FIBA)
    trk = pipeline.tracking_frame(recs, teams, FIBA, cfg, args.game_id, fps)
    args.out.mkdir(parents=True, exist_ok=True)
    trk.to_parquet(args.out / "tracking.parquet")
    stats = pipeline.run_stats(recs, trk, teams, cfg.cut_threshold)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    pipeline.render_annotated(args.video, recs, teams, FIBA, args.out / "annotated_raw.mp4")
    print("wrote", args.out / "annotated_raw.mp4")

    # top-down replay of the longest calibrated segment
    cal = [r.frame for r in recs if r.H is not None]
    best, cur = [], []
    for f in cal:
        cur = [*cur, f] if cur and f == cur[-1] + 1 else [f]
        best = cur if len(cur) > len(best) else best
    if best:
        seg = trk[(trk["frame"] >= best[0]) & (trk["frame"] <= best[-1])]
        styles = {
            "team_light": TeamStyle("light jerseys", "#9aa5b1"),
            "team_dark": TeamStyle("dark jerseys", "#1f2a44"),
            "unknown": TeamStyle("unknown team", "#c8c8c8"),
        }
        title = f"CV baseline top-down, frames {best[0]}-{best[-1]}"
        animate_frames(
            seg, FIBA, args.out / "topdown.gif", fps=15, stride=2, team_styles=styles, title=title
        )
        print("wrote", args.out / "topdown.gif")


if __name__ == "__main__":
    main()
