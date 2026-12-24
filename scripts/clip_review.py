"""Clip review: check player ids, ball holder and possession boundaries by watching clips.

    # 1. render 30 clips (rings and ball holder drawn in; stays in the gitignored data folder)
    uv run --no-sync python scripts/clip_review.py render --dir data/interim/cv/<id> \
        --video data/raw/video/<id>/full.mp4
    # 2. watch and answer in the browser (local only); run it again to resume
    uv run --no-sync python scripts/clip_review.py review --dir data/interim/cv/<id> --game-id g1
    # 3. numbers
    uv run --no-sync python scripts/clip_review.py score --game-id g1
    # chosen possessions in their own folder and answer store, e.g. after a fix:
    #   render ... --ids 7,13 --out clip_review_moved; review ... --out clip_review_moved
    #   --game-id g1-moved

The clips are a random draw of one team's half-court possessions, good and bad ones alike.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.labeling.review import MODE, ReviewApp, review_scores, serve_review
from playread.labeling.store import LabelStore

BOX = ["x0", "y0", "x1", "y1"]
# BGR, one per letter A-E; the letter carries the identity, the colour only helps
COLORS = [(60, 170, 255), (235, 160, 60), (120, 220, 90), (200, 110, 235), (80, 230, 240)]


def shown_boxes(g: pd.DataFrame, gap: int = 4) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """player -> (frames, boxes) as seen by the tracker; drawn in between only over `gap`."""
    return {
        str(k)[-1]: (p["frame"].to_numpy(), p[BOX].to_numpy(float))
        for k, p in g.sort_values("frame").groupby("player")
    }


def box_at(f: int, fr: np.ndarray, boxes: np.ndarray, gap: int = 4) -> np.ndarray | None:
    j = int(np.searchsorted(fr, f))
    if j < len(fr) and fr[j] == f:
        return boxes[j]
    if 0 < j < len(fr) and fr[j] - fr[j - 1] <= gap:
        w = (f - fr[j - 1]) / (fr[j] - fr[j - 1])
        return (1 - w) * boxes[j - 1] + w * boxes[j]
    return None


def text(img, s, org, scale=0.8, color=(255, 255, 255)) -> None:
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw(img, f, players, held: str | None, state: str, phase: str) -> None:
    for name, (fr, boxes) in players.items():
        b = box_at(f, fr, boxes)
        if b is None:
            continue
        c = COLORS[(ord(name) - 65) % len(COLORS)]
        x, y, w = int((b[0] + b[2]) / 2), int(b[3]), int(max(b[2] - b[0], 24))
        cv2.ellipse(img, (x, y), (int(w * 0.7), int(w * 0.25)), 0, 0, 360, c, 3, cv2.LINE_AA)
        text(img, name, (x - 9, int(b[1]) - 8), 0.9, c)
        if name == held:
            tip = (x, int(b[1]) - 38)
            tri = np.array([tip, (x - 14, tip[1] - 22), (x + 14, tip[1] - 22)], np.int32)
            cv2.fillPoly(img, [tri], (0, 140, 255), cv2.LINE_AA)
    text(img, phase, (24, 40), 0.9)
    ball = {"held": f"ball: {held}", "air": "ball: in the air", "unknown": "ball: not known"}
    ball["other"] = "ball: not with a tracked attacker"
    if phase == "POSSESSION":
        text(img, ball[state], (24, 76), 0.8, (0, 180, 255))


def render_clip(cap, fps, p, parts, g, h, out: Path, size, margin: float) -> tuple[float, dict]:
    """-> (seconds of clip, {video frame: clip time})."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24"]
    cmd += ["-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264"]
    cmd += ["-preset", "veryfast", "-crf", "23", "-g", "15", "-pix_fmt", "yuv420p"]
    cmd += ["-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)  # noqa: S603 - fixed arguments, no shell
    players = shown_boxes(g[g["team_id"] == p.offense])
    hf, hs, hp = h["frame"].to_numpy(), h["state"].to_numpy(), h["player"].to_numpy()
    n, at = 0, {}
    for k, (a, b) in enumerate(parts):
        lo = a - margin if k == 0 else a
        hi = b + margin if k == len(parts) - 1 else b
        f0, f1 = int(max(lo, 0) * fps), int(hi * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        for f in range(f0, f1):
            ok, img = cap.read()
            if not ok:
                break
            t = f / fps
            phase = "before START" if t < a and k == 0 else "POSSESSION"
            phase = "after END" if t >= b and k == len(parts) - 1 else phase
            state, held = "unknown", None
            if len(hf):
                j = int(np.abs(hf - f).argmin())
                if abs(hf[j] - f) <= 2:
                    state = hs[j]
                    held = str(hp[j])[-1] if state == "held" else None
            draw(img, f, players, held, state, phase)
            if k > 0 and f - f0 < fps:
                text(img, "clock was stopped, cut", (24, 112), 0.7)
            if phase == "POSSESSION":
                at[f] = n / fps
            proc.stdin.write(cv2.resize(img, size).tobytes())
            n += 1
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed on {out}")
    return n / fps, at


def cmd_render(a) -> None:
    src, out = a.dir / "possessions", a.dir / a.out
    out.mkdir(exist_ok=True)
    if (out / "clips.json").exists() and not a.force:
        raise SystemExit(f"{out / 'clips.json'} exists: answers belong to it (--force to redo)")
    poss = pd.read_parquet(src / "poss.parquet")
    u = pd.read_parquet(src / "usable.parquet")
    lineups = pd.read_parquet(src / "lineups.parquet")
    holders = pd.read_parquet(src / "holders.parquet")
    ids = u.loc[u["half_court"] & (u["offense"] == a.team), "possession_id"].to_numpy()
    rng = np.random.default_rng(a.seed)
    pick = rng.permutation(ids)[: a.n]
    if a.ids:  # chosen possessions instead of a random draw (e.g. the ones a fix moved)
        pick = [int(x) for x in a.ids.split(",")]
    cap = cv2.VideoCapture(str(a.video))
    fps, clips = cap.get(cv2.CAP_PROP_FPS), []
    for i, pid in enumerate(pick):
        p = poss[poss["possession_id"] == pid].iloc[0]
        parts = json.loads(p["parts"])
        h = holders[holders["possession_id"] == pid].sort_values("frame")
        g = lineups[lineups["possession_id"] == pid]
        key = f"c{i:02d}_p{pid:03d}"
        dur, at = render_clip(
            cap, fps, p, parts, g, h, out / f"{key}.mp4", (a.width, a.width * 9 // 16), a.margin
        )
        # moments to ask about: drawn from all moments where the program says it knows
        known = h[h["state"].isin(["held", "air"]) & h["frame"].isin(at)]
        m = known.iloc[np.sort(rng.permutation(len(known))[: a.moments])]
        moments = [
            dict(
                t=round(at[r.frame] + 0.5 / fps, 4),
                frame=int(r.frame),
                state=r.state,
                player=str(r.player)[-1] if r.state == "held" else None,
            )
            for r in m.itertuples()
        ]
        clips.append(
            dict(
                key=key,
                possession_id=int(pid),
                duration_s=round(dur, 3),
                live_s=round(float(p["live_s"]), 2),
                moments=moments,
            )
        )
        print(f"{i + 1}/{len(pick)} {key} {dur:.0f} s", flush=True)
    (out / "clips.json").write_text(json.dumps(clips, indent=1))
    tot = sum(c["duration_s"] for c in clips)
    print(f"{len(clips)} clips, {tot / 60:.1f} min of play = {tot / 30:.1f} min at half speed")


def cmd_review(a) -> None:
    out = a.dir / a.out
    clips = json.loads((out / "clips.json").read_text())
    serve_review(ReviewApp(clips, out, LabelStore(a.game_id), a.labeler), a.port)


def cmd_score(a) -> None:
    print(json.dumps(review_scores(LabelStore(a.game_id).latest(MODE)), indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["render", "review", "score"])
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--video", type=Path)
    ap.add_argument("--team", default="team_light")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--moments", type=int, default=3, help="ball checks per clip")
    ap.add_argument("--margin", type=float, default=2.0, help="seconds before and after")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids", help="comma-separated possession ids to render instead of a draw")
    ap.add_argument("--out", default="clip_review", help="clip folder inside --dir")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--game-id", default="g1")
    ap.add_argument("--labeler", default="me")
    ap.add_argument("--port", type=int, default=8767)
    a = ap.parse_args()
    {"render": cmd_render, "review": cmd_review, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
