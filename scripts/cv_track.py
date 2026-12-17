"""Tracking comparison on a stretch of one NBB game: trackers x (no stitch / stitch), ball
holder, replay detection, PnRs from the plays layer and the PnR-window ID-stability metric.

    uv run --extra cv python scripts/cv_track.py --video data/raw/video/<id>/full.mp4 \
        --calib <keyframe jsons...> --start 1500 --minutes 15 --game-id g1 \
        --weights models/runs/det_public_v1/weights/best.pt --out data/interim/cv/<id>/track

The video pass is cached in --out (detections, frames, patches); delete it to recompute.
Writes results.json / results.md, segments.csv, replay_check.jpg and per-variant tracking.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.config import from_dict, load_config, load_yaml
from playread.cv.camera import CameraTracker
from playread.cv.detector import DET_MAP, UltralyticsDetector
from playread.cv.pipeline import BaselineConfig, get, load_calibration
from playread.cv.run import (
    TrackRunConfig,
    assemble,
    motion_pass,
    retrack,
    segment_table,
    segment_track_stats,
    track_stats,
    video_pass,
)
from playread.cv.scoreboard import clock_at
from playread.cv.segments import SegmentConfig
from playread.plays.screens import ScreenConfig
from playread.tracking.windows import (
    WindowConfig,
    ball_rows_25hz,
    detect_pnrs,
    resample_25hz,
    role_stability,
    window_id_coverage,
    windows,
)


def video_size(video) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(video))
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return size


def keyframes(calibs, spec):
    out = []
    for c in calibs:
        meta = json.loads(Path(c).read_text(encoding="utf-8"))
        idx, H = load_calibration(Path(c), spec)
        cap = cv2.VideoCapture(str(meta["video"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        cap.release()
        out.append((idx, img, H))
    return out


def replay_sheet(video: str, segs: pd.DataFrame, path: Path, n: int = 12) -> None:
    rep = segs[segs["replay"]]
    if rep.empty:
        return
    cap = cv2.VideoCapture(video)
    tiles = []
    for r in rep.iloc[np.linspace(0, len(rep) - 1, min(n, len(rep))).astype(int)].itertuples():
        cap.set(cv2.CAP_PROP_POS_FRAMES, (r.start_frame + r.end_frame) // 2)
        ok, img = cap.read()
        if not ok:
            continue
        cv2.putText(
            img,
            f"seg {r.seg_id} {r.replay_reason} sb={r.scoreboard:.2f} dup={r.dup_share:.2f}",
            (10, 40),
            0,
            0.9,
            (0, 255, 255),
            2,
        )
        tiles.append(cv2.resize(img, (640, 360)))
    cap.release()
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(
        str(path), np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)])
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--calib", nargs="+", required=True)
    ap.add_argument("--start", type=float, help="clip start (s); or use --live")
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument(
        "--live", type=Path, help="clock runs.csv (scripts/game_clock.py): process only those"
    )
    ap.add_argument("--trackers", help="comma list of configured trackers (default: all)")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--game-id", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/cv_track.yaml"))
    ap.add_argument("--retrack", action="store_true", help="re-run trackers from the cache")
    ap.add_argument("--rewarp", action="store_true", help="recompute camera motion too")
    a = ap.parse_args()
    spec, base = get("FIBA"), BaselineConfig.load()
    run_yaml = load_yaml(a.config) if a.config.exists() else {}
    cfg = TrackRunConfig(
        stride=a.stride,
        scoreboard_box=tuple(base.camera.ignore_boxes[0]),
        overlays=tuple(tuple(b) for b in base.camera.ignore_boxes),
        frame_size=video_size(a.video),
        segments=from_dict(SegmentConfig, run_yaml.get("segments") or {}),
        team_split_window=int(run_yaml.get("team_split_window", 0)),
    )
    if a.trackers:
        cfg.trackers = {k: v for k, v in cfg.trackers.items() if k in a.trackers.split(",")}
    runs = pd.read_csv(a.live) if a.live else None
    if runs is not None:
        intervals = list(zip(runs["t0"], runs["t1"], strict=True))
    elif a.start is not None:
        intervals = [(a.start, a.start + a.minutes * 60)]
    else:
        raise SystemExit("give --start or --live")
    a.out.mkdir(parents=True, exist_ok=True)
    cache = a.out / "cache"
    if (cache / "dets.parquet").exists():
        frames = pd.read_parquet(cache / "frames.parquet")
        dets = pd.read_parquet(cache / "dets.parquet")
        sb, th = np.load(cache / "scoreboard.npy"), np.load(cache / "thumbs.npy")
        meta = json.loads((cache / "meta.json").read_text())
        fps = meta["fps"]
        if meta.get("warp") != "lk" or a.retrack or a.rewarp:
            # older cache (warp from differenced calibrations) or forced: recompute the camera
            # motion with optical flow and re-run the trackers from the cached detections
            print("motion pass + re-tracking from cached detections", flush=True)
            if "warp" not in frames.columns or a.rewarp:
                frames["warp"] = [
                    w.ravel().tolist() if w is not None else None
                    for w in motion_pass(a.video, frames, dets, base.camera)
                ]
                frames.to_parquet(cache / "frames.parquet")  # before re-tracking
            dets = retrack(dets, frames, frames["warp"].tolist(), cfg, fps)
            dets.to_parquet(cache / "dets.parquet")
            (cache / "meta.json").write_text(json.dumps(meta | {"warp": "lk"}))
    else:
        det = UltralyticsDetector(
            a.weights,
            class_map=DET_MAP,
            imgsz=1024,
            conf={"player": 0.25, "referee": 0.25, "ball": 0.1, "rim": 0.25},
        )
        cam = CameraTracker(base.camera, keyframes(a.calib, spec))
        frames, dets, sb, th, fps = video_pass(a.video, intervals, det, cam, spec, cfg)
        cache.mkdir(exist_ok=True)
        frames.to_parquet(cache / "frames.parquet")
        dets.to_parquet(cache / "dets.parquet")
        np.save(cache / "scoreboard.npy", sb)
        np.save(cache / "thumbs.npy", th)
        (cache / "meta.json").write_text(json.dumps({"fps": fps, "warp": "lk"}))
    seg, segs = segment_table(frames, sb, th, cfg)
    segs.to_csv(a.out / "segments.csv", index=False)
    replay_sheet(a.video, segs, a.out / "replay_check.jpg")
    game = segs[~segs["replay"]]
    summary = dict(
        video=a.video,
        start_s=a.start,
        minutes=a.minutes if runs is None else None,
        live_runs=None if runs is None else len(runs),
        live_s=None if runs is None else round(float((runs["t1"] - runs["t0"]).sum()), 1),
        fps=fps,
        stride=a.stride,
        frames=len(frames),
        mapped_share=round(float((frames["how"] != "lost").mean()), 3),
        segments=len(segs),
        replay_segments=int(segs["replay"].sum()) if len(segs) else 0,
        replay_reasons=segs.loc[segs["replay"], "replay_reason"].value_counts().to_dict()
        if len(segs)
        else {},
        game_segment_s=round(float(game["duration_s"].sum()), 1),
        median_game_segment_s=round(float(game["duration_s"].median()), 1) if len(game) else 0,
        config=asdict(cfg),
    )
    scfg = load_config(ScreenConfig, "screens")
    wcfg = WindowConfig()
    results = []
    for tracker in cfg.trackers:
        for do_stitch in (False, True):
            name = f"{tracker}{'+stitch' if do_stitch else ''}"
            tf, holders = assemble(
                frames,
                dets,
                seg,
                segs,
                tracker,
                spec,
                cfg,
                do_stitch=do_stitch,
                game_id=a.game_id,
                fps=fps,
            )
            p25 = resample_25hz(tf)
            ball = ball_rows_25hz(holders, p25)
            tf25 = pd.concat([p25, ball.drop(columns="holder")], ignore_index=True)
            if runs is not None:  # game time, as the SportVU loader provides it
                tf25["period"], tf25["game_clock"] = clock_at(tf25["t"].to_numpy(float), runs)
            wins = windows(pd.concat([p25, ball], ignore_index=True), segs, wcfg)
            pnrs = detect_pnrs(tf25, wins, spec, scfg, wcfg)
            stab = role_stability(tf25, pnrs, wcfg)
            cov = window_id_coverage(p25, segs, wcfg)
            st = holders["state"].value_counts(normalize=True)
            per_seg = segment_track_stats(tf, frames, seg)
            r = dict(
                variant=name,
                **track_stats(tf),
                seg_tracks_median=float(per_seg["tracks"].median()) if len(per_seg) else None,
                seg_median_track_s_median=round(float(per_seg["median_track_s"].median()), 2)
                if len(per_seg)
                else None,
                ball_held=round(float(st.get("held", 0)), 3),
                ball_air=round(float(st.get("air", 0)), 3),
                ball_unknown=round(float(st.get("unknown", 0)), 3),
                ball_filled=round(float(holders["filled"].mean()), 3) if len(holders) else 0,
                win5s_stable_ids_median=float(cov["stable_ids"].median()) if len(cov) else None,
                win5s_share_ge8=round(float((cov["stable_ids"] >= 8).mean()), 3)
                if len(cov)
                else None,
                windows=len(wins),
                pnrs=len(stab),
                pnr_stable=int(stab["stable"].sum()) if len(stab) else 0,
                pnr_stable_share=round(float(stab["stable"].mean()), 3) if len(stab) else None,
            )
            results.append(r)
            print(r, flush=True)
            vdir = a.out / name.replace("+", "_")
            vdir.mkdir(exist_ok=True)
            tf.to_parquet(vdir / "tracking.parquet")
            tf25.to_parquet(vdir / "tracking_25hz.parquet")
            holders.to_parquet(vdir / "ball_holder.parquet")
            stab.to_parquet(vdir / "pnrs.parquet")
            per_seg.to_csv(vdir / "segments_tracks.csv", index=False)
    summary["results"] = results
    (a.out / "results.json").write_text(
        json.dumps(summary, indent=1, default=str), encoding="utf-8"
    )
    df = pd.DataFrame(results)
    md = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    (a.out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
