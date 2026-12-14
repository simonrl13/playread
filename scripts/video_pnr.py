"""Video PnRs, human in the loop: recall-first candidates -> clips -> confirm -> evaluate.

    # 1. candidates over a full-game tracking run (scripts/cv_track.py --live ...)
    uv run --extra cv python scripts/video_pnr.py candidates --track-dir <run> \
        --runs <id>/clock/runs.csv --out <id>/video_pnr
    # 2. confirm clips (JPEG frames, BH / S marked) for one period or all
    uv run --extra cv python scripts/video_pnr.py render --video <full.mp4> --track-dir <run> \
        --dir <id>/video_pnr [--period 3]
    # 3. confirm in the browser (local only)
    uv run --extra cv python scripts/video_pnr.py confirm --dir <id>/video_pnr --game-id g2
    # 4. ground truth file + where to watch, then evaluation
    uv run --extra cv python scripts/video_pnr.py gt-template --runs <id>/clock/runs.csv \
        --period 3 --video-id <youtube id> --out data/labels/g2/video_pnr_gt_3P.txt
    uv run --extra cv python scripts/video_pnr.py eval --gt data/labels/g2/video_pnr_gt_3P.txt \
        --runs <id>/clock/runs.csv --track-dir <run> --dir <id>/video_pnr --game-id g2 --period 3

Thresholds: configs/video_pnr.yaml (candidates, windows, eval).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.config import from_dict, load_config, load_yaml
from playread.cv.pipeline import get
from playread.cv.scoreboard import clock_at
from playread.labeling.confirm import MODE, ConfirmApp, serve_confirm
from playread.labeling.store import LabelStore
from playread.plays.candidates import CandidateConfig
from playread.plays.screens import ScreenConfig
from playread.tracking.pnr_eval import (
    FUNNEL_STEPS,
    EvalConfig,
    funnel,
    gt_to_video,
    parse_gt,
    precision_recall,
)
from playread.tracking.windows import (
    WindowConfig,
    ball_rows_25hz,
    detect_candidates,
    detect_pnrs,
    role_stability,
    windows,
)

CONFIG = Path("configs/video_pnr.yaml")


def _cfg():
    y = load_yaml(CONFIG)
    return (
        from_dict(CandidateConfig, y["candidates"]),
        from_dict(WindowConfig, y["windows"]),
        from_dict(EvalConfig, y["eval"]),
    )


def _clock_label(period, clock) -> str:
    if not np.isfinite(clock) or not np.isfinite(period):
        return "?"
    if clock >= 60:
        c = int(np.ceil(clock))  # the scorebug shows 6:40 while 399 < clock <= 400
        return f"{int(period)}P {c // 60}:{c % 60:02d}"
    return f"{int(period)}P {clock:.1f}"


def _in_runs(t: np.ndarray, runs: pd.DataFrame) -> np.ndarray:
    m = np.zeros(len(t), bool)
    for r in runs.itertuples():
        m |= (t >= r.t0) & (t <= r.t1)
    return m


def load_run(track_dir: Path, variant: str):
    v = track_dir / variant
    tf25 = pd.read_parquet(v / "tracking_25hz.parquet")
    players = tf25[tf25["entity_id"] != "ball"]
    holders = pd.read_parquet(v / "ball_holder.parquet")
    ball = ball_rows_25hz(holders, players)
    segs = pd.read_csv(track_dir / "segments.csv")
    frames = pd.read_parquet(track_dir / "cache" / "frames.parquet")
    return players, ball, segs, frames


def cmd_candidates(a) -> None:
    ccfg, wcfg, _ = _cfg()
    spec = get("FIBA")
    players, ball, segs, _ = load_run(a.track_dir, a.variant)
    runs = pd.read_csv(a.runs)
    wins = windows(pd.concat([players, ball], ignore_index=True), segs, wcfg)
    tf25 = pd.concat([players, ball.drop(columns="holder")], ignore_index=True)
    c = detect_candidates(tf25, wins, spec, ccfg)
    if len(c):
        c = c[_in_runs(c["t"].to_numpy(float), runs)].reset_index(drop=True)
        per, clk = clock_at(c["t"].to_numpy(float), runs)
        c["period"], c["game_clock"] = per, clk
        c["clock_label"] = [_clock_label(p, k) for p, k in zip(per, clk, strict=True)]
        c["key"] = [
            f"{lab.replace(' ', '_').replace(':', '')}_f{int(f)}"
            for lab, f in zip(c["clock_label"], c["frame"], strict=True)
        ]
    a.out.mkdir(parents=True, exist_ok=True)
    c.to_csv(a.out / "candidates.csv", index=False)
    live_min = float((runs["t1"] - runs["t0"]).sum()) / 60
    print(f"{len(c)} candidates in {live_min:.0f} live minutes ({len(wins)} windows)")
    if len(c):
        print(c.groupby("period").size().to_string())


def cmd_render(a) -> None:
    _, _, ecfg = _cfg()
    cands = pd.read_csv(a.dir / "candidates.csv")
    if a.period:
        cands = cands[cands["period"] == a.period]
    players, _, _, frames = load_run(a.track_dir, a.variant)
    pos = players.set_index(["frame", "entity_id"])[["x", "y"]]
    fH = frames.dropna(subset=["H"])
    ft = fH["t"].to_numpy(float)
    cap = cv2.VideoCapture(a.video)
    vfps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, int(round(vfps / ecfg.clip_fps)))
    out_dir = a.dir / "clips"
    n_frames = {}
    for k, c in enumerate(cands.itertuples()):
        f0 = int((c.t - ecfg.clip_before_s) * vfps)
        f1 = int((c.t + ecfg.clip_after_s) * vfps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        d = out_dir / c.key
        d.mkdir(parents=True, exist_ok=True)
        n = 0
        for i in range(f0, f1 + 1):
            if not cap.grab():
                break
            if (i - f0) % step:
                continue
            _, img = cap.retrieve()
            tt = i / vfps
            j = int(np.argmin(np.abs(ft - tt))) if len(ft) else -1
            if j >= 0 and abs(ft[j] - tt) <= 0.25:
                H = np.asarray(fH["H"].iloc[j], float).reshape(3, 3)
                for eid, lab, col in (
                    (c.screenee_id, "BH", (0, 215, 255)),
                    (c.screener_id, "S", (255, 120, 0)),
                ):
                    key = (int(round(tt * 25)), eid)
                    if key in pos.index:
                        xy = pos.loc[key].to_numpy(float).reshape(1, 1, 2)
                        u, v = cv2.perspectiveTransform(xy, H)[0, 0]
                        cv2.circle(img, (int(u), int(v)), 14, col, 3)
                        cv2.putText(img, lab, (int(u) + 14, int(v) - 14), 0, 0.9, col, 2)
            if abs(tt - c.t) <= 0.5 / ecfg.clip_fps * step:
                cv2.rectangle(img, (2, 2), (img.shape[1] - 3, img.shape[0] - 3), (0, 0, 255), 6)
            cv2.putText(
                img, f"{c.clock_label}  {tt - c.t:+.1f}s", (20, 40), 0, 1.0, (255, 255, 255), 2
            )
            img = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(d / f"{n:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            n += 1
        n_frames[c.key] = n
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(cands)} clips", flush=True)
    cap.release()
    allc = pd.read_csv(a.dir / "candidates.csv")
    allc["n_frames"] = allc["key"].map(n_frames).fillna(allc.get("n_frames", 0)).fillna(0)
    allc.to_csv(a.dir / "candidates.csv", index=False)
    print(f"{len(n_frames)} clips -> {out_dir}")


def cmd_confirm(a) -> None:
    _, _, ecfg = _cfg()
    c = pd.read_csv(a.dir / "candidates.csv")
    c = c[c.get("n_frames", 0) > 0]
    if a.period:
        c = c[c["period"] == a.period]
    app = ConfirmApp(c, a.dir / "clips", float(ecfg.clip_fps), LabelStore(a.game_id), a.labeler)
    serve_confirm(app, a.port)


def cmd_gt_template(a) -> None:
    runs = pd.read_csv(a.runs)
    r = runs[runs["period"] == a.period]
    t0, t1 = float(r["t0"].min()), float(r["t1"].max())
    hms = lambda s: f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}"  # noqa: E731
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if not a.out.exists():
        a.out.write_text(
            f"# Real PnRs (on-ball screens), period {a.period}, one per line: the game clock\n"
            f"# when the screen is set, e.g. '{a.period}P 6:40'\n"
            f"# (last minute: '{a.period}P 45.2').\n"
            "# Anything after the clock is a note (e.g. 'slip', 'dho', 'unsure').\n"
            "# Lines starting with # are ignored.\n"
            f"# Watch: video {a.video_id} from {hms(t0 - 10)} to {hms(t1 + 5)}\n",
            encoding="utf-8",
        )
    print(
        f"period {a.period}: video {hms(t0)} -> {hms(t1)} "
        f"({(t1 - t0) / 60:.1f} min of video, {(r['t1'] - r['t0']).sum() / 60:.1f} min live)"
    )
    print(f"YouTube: https://www.youtube.com/watch?v={a.video_id}&t={int(t0) - 10}s")
    print(f"write PnRs into {a.out}")


def cmd_eval(a) -> None:
    ccfg, _, ecfg = _cfg()
    spec = get("FIBA")
    runs = pd.read_csv(a.runs)
    gt = gt_to_video(parse_gt(a.gt.read_text(encoding="utf-8")), runs)
    if a.period:
        gt = gt[gt["period"] == a.period]
    stretch = runs[runs["period"] == a.period] if a.period else runs
    in_stretch = lambda t: _in_runs(np.asarray(t, float), stretch)  # noqa: E731
    players, ball, segs, frames = load_run(a.track_dir, a.variant)
    # strict pipeline (as in cv_track.py) for the funnel
    scfg = load_config(ScreenConfig, "screens")
    wcfg = WindowConfig()
    wins = windows(pd.concat([players, ball], ignore_index=True), segs, wcfg)
    tf25 = pd.concat([players, ball.drop(columns="holder")], ignore_index=True)
    pnrs = role_stability(tf25, detect_pnrs(tf25, wins, spec, scfg, wcfg), wcfg)
    strict_t = pnrs["t"].to_numpy(float) if len(pnrs) else np.array([])
    strict_t = strict_t[in_stretch(strict_t)] if len(strict_t) else strict_t
    fun = funnel(gt, frames=frames, segs=segs, tf25=players, ball25=ball, wins=wins,
                 pnrs=pnrs, spec=spec, scfg=scfg, tol=ecfg.match_tol_s)  # fmt: skip
    counts = fun["lost_at"].value_counts().reindex(FUNNEL_STEPS, fill_value=0)
    cands = pd.read_csv(a.dir / "candidates.csv")
    ct = cands["t"].to_numpy(float)
    ct = ct[in_stretch(ct)]
    res = {
        "gt": len(gt),
        "gt_unmapped": int(gt["t"].isna().sum()),
        "strict": precision_recall(gt["t"], strict_t, ecfg.match_tol_s),
        "strict_stable": int(counts["detected"]),
        "funnel": counts.to_dict(),
        "candidates": precision_recall(gt["t"], ct, ecfg.match_tol_s),
    }
    labels = LabelStore(a.game_id).latest(MODE)
    if labels:
        lab = pd.DataFrame([{"key": k, **r["labels"]} for k, r in labels.items()]).merge(
            cands[["key", "t"]], on="key"
        )
        lab = lab[in_stretch(lab["t"])]
        yes = lab.loc[lab["is_pnr"] == "yes", "t"].to_numpy(float)
        res["confirmed"] = precision_recall(gt["t"], yes, ecfg.match_tol_s) | {
            "labelled": len(lab),
            "answers": lab["is_pnr"].value_counts().to_dict(),
        }
        all_lab = pd.DataFrame([r["labels"] for r in labels.values()])
        per_item = float(all_lab["elapsed_s"].median())
        res["confirm_time"] = {
            "items": len(all_lab),
            "total_min": round(float(all_lab["elapsed_s"].sum()) / 60, 1),
            "median_s_per_candidate": round(per_item, 1),
            "est_min_per_game": round(per_item * len(cands) / 60, 1),
            "candidates_per_game": len(cands),
        }
    fun.to_csv(a.dir / f"funnel_{a.gt.stem}.csv", index=False)
    (a.dir / f"eval_{a.gt.stem}.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("candidates")
    p.add_argument("--track-dir", type=Path, required=True)
    p.add_argument("--variant", default="botsort_stitch")
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("render")
    p.add_argument("--video", required=True)
    p.add_argument("--track-dir", type=Path, required=True)
    p.add_argument("--variant", default="botsort_stitch")
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--period", type=int)
    p = sub.add_parser("confirm")
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--game-id", required=True)
    p.add_argument("--period", type=int)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--labeler", default="me")
    p = sub.add_parser("gt-template")
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--period", type=int, required=True)
    p.add_argument("--video-id", required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("eval")
    p.add_argument("--gt", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--track-dir", type=Path, required=True)
    p.add_argument("--variant", default="botsort_stitch")
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--game-id", required=True)
    p.add_argument("--period", type=int)
    a = ap.parse_args()
    {
        "candidates": cmd_candidates,
        "render": cmd_render,
        "confirm": cmd_confirm,
        "gt-template": cmd_gt_template,
        "eval": cmd_eval,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
