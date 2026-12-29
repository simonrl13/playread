"""Milestone 3 reference: Simon taps the actions in 30 possessions of g1 (one arena).

    # 1. draw 30 Unifacisa half-court possessions (seeded; 10 tune, 20 test, recorded in a
    #    manifest) and render plain clips: no rings, letters, arrows or detector output
    uv run --no-sync python scripts/tap_actions.py render --dir data/interim/cv/Yft3KKokLs4 \
        --video data/raw/video/Yft3KKokLs4/full.mp4 --game-id g1
    # 2. tap in the browser (local only); run it again to resume
    uv run --no-sync python scripts/tap_actions.py tap --dir data/interim/cv/Yft3KKokLs4 \
        --game-id g1
    # 3. score detections (parquet: possession_id, type, t in video seconds) on one split;
    #    the test split can be scored once only, after tuning on the 10 is frozen
    uv run --no-sync python scripts/tap_actions.py score --game-id g1 --split tune --pred <file>

A fresh test set over several games (one manifest and answer store for the set):

    uv run --no-sync python scripts/tap_actions.py render-set --set m3_fresh \
        --games g5:data/interim/cv/dtcHtzfk8Ms,g6:data/interim/cv/3-JkZlh2mOY
    uv run --no-sync python scripts/tap_actions.py tap --dir data/interim/cv/m3_fresh \
        --game-id m3_fresh
    uv run --no-sync python scripts/tap_actions.py score --game-id m3_fresh --split test \
        --pred <file with game_id, possession_id, type, t>

Keys and definitions: docs/TAPPING.md. Scoring, fixed before tapping: docs/RESULTS.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import cv2
import pandas as pd

from playread.labeling.review import serve_review
from playread.labeling.schema import LabelError
from playread.labeling.store import LabelStore
from playread.labeling.taps import (
    MODE,
    TapApp,
    draw_tap_set,
    score_taps,
    split_rows,
)

SEED, N, N_TUNE = 20261224, 30, 10
SET_SEED, SET_N = 20261229, 20  # fresh test set (2026-12-29): all test, no tune


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()  # noqa: S603,S607


def manifest_path(game_id: str) -> Path:
    return LabelStore(game_id).dir / "action_tap_manifest.json"


def text(img, s, org, scale=0.7) -> None:
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def render_plain(cap, fps, parts, out: Path, size, margin: float) -> tuple[float, list]:
    """The possession's live stretches, `margin` s before the first and after the last, with
    nothing drawn but a note after a cut. -> (clip seconds, [clip_t0, video_t0, length])."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24"]
    cmd += ["-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264"]
    cmd += ["-preset", "veryfast", "-crf", "23", "-g", "15", "-pix_fmt", "yuv420p"]
    cmd += ["-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)  # noqa: S603 - fixed arguments, no shell
    n, segments = 0, []
    for k, (a, b) in enumerate(parts):
        lo = a - margin if k == 0 else a
        hi = b + margin if k == len(parts) - 1 else b
        f0, f1 = int(max(lo, 0) * fps), int(hi * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        n0 = n
        for f in range(f0, f1):
            ok, img = cap.read()
            if not ok:
                break
            if k > 0 and f - f0 < fps:
                text(img, "clock was stopped, cut", (24, 40))
            proc.stdin.write(cv2.resize(img, size).tobytes())
            n += 1
        segments.append([round(n0 / fps, 4), round(f0 / fps, 4), round((n - n0) / fps, 4)])
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed on {out}")
    return n / fps, segments


def cmd_render(a) -> None:
    src, out, man = a.dir / "possessions", a.dir / "action_tap", manifest_path(a.game_id)
    if man.exists() and not a.force:
        raise SystemExit(f"{man} exists: the draw is fixed (--force only before any tapping)")
    poss = pd.read_parquet(src / "poss.parquet")
    u = pd.read_parquet(src / "usable.parquet")
    pool = u.loc[u["half_court"] & (u["offense"] == a.team), "possession_id"].to_numpy()
    draw = draw_tap_set(pool, N, N_TUNE, SEED)
    usable = set(u.loc[u["half_court"] & u["usable"], "possession_id"].astype(int))
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(a.video))
    fps, clips = cap.get(cv2.CAP_PROP_FPS), []
    for d in draw:
        p = poss[poss["possession_id"] == d["possession_id"]].iloc[0]
        parts = json.loads(p["parts"])
        key = f"t{d['order']:02d}"
        dur, seg = render_plain(cap, fps, parts, out / f"{key}.mp4", (1280, 720), a.margin)
        clips.append(
            d
            | dict(
                key=key,
                duration_s=round(dur, 3),
                segments=seg,
                usable=d["possession_id"] in usable,
            )
        )
        print(f"{key} {dur:.0f} s", flush=True)
    (out / "clips.json").write_text(
        json.dumps([dict(key=c["key"], duration_s=c["duration_s"]) for c in clips], indent=1)
    )
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(
        json.dumps(
            dict(
                created=datetime.now(UTC).isoformat(timespec="seconds"),
                seed=SEED,
                n=N,
                n_tune=N_TUNE,
                team=a.team,
                margin_s=a.margin,
                pool=len(pool),
                poss_sha256=sha256(src / "poss.parquet"),
                clips=clips,
            ),
            indent=1,
        )
    )
    print(f"manifest: {man}")


def cmd_render_set(a) -> None:
    """Draw `SET_N` attacking half-court possessions of `--team` from several games (all of
    them test) and render their clips into data/interim/cv/<set>/action_tap."""
    games = dict(g.split(":", 1) for g in a.games.split(","))
    out, man = Path("data/interim/cv") / a.set / "action_tap", manifest_path(a.set)
    if man.exists() and not a.force:
        raise SystemExit(f"{man} exists: the draw is fixed (--force only before any tapping)")
    pool, info = [], {}
    for k, (gid, d) in enumerate(games.items()):
        src = Path(d) / "possessions"
        u = pd.read_parquet(src / "usable.parquet")
        ids = u.loc[u["half_court"] & (u["offense"] == a.team), "possession_id"].astype(int)
        pool += [k * 100000 + i for i in ids]
        info[gid] = dict(
            dir=str(Path(d).as_posix()),
            pool=int(len(ids)),
            poss_sha256=sha256(src / "poss.parquet"),
            usable=set(u.loc[u["half_court"] & u["usable"], "possession_id"].astype(int)),
            poss=pd.read_parquet(src / "poss.parquet").set_index("possession_id"),
        )
    gids = list(games)
    draw = draw_tap_set(pool, SET_N, 0, SET_SEED)
    out.mkdir(parents=True, exist_ok=True)
    clips = []
    caps = {
        g: cv2.VideoCapture(str(Path("data/raw/video") / Path(info[g]["dir"]).name / "full.mp4"))
        for g in gids
    }
    for dr in draw:
        gid, pid = gids[dr["possession_id"] // 100000], dr["possession_id"] % 100000
        cap = caps[gid]
        parts = json.loads(info[gid]["poss"].loc[pid, "parts"])
        key = f"t{dr['order']:02d}"
        dur, seg = render_plain(
            cap, cap.get(cv2.CAP_PROP_FPS), parts, out / f"{key}.mp4", (1280, 720), a.margin
        )
        clips.append(
            dict(
                possession_id=int(pid),
                game_id=gid,
                split="test",
                order=dr["order"],
                key=key,
                duration_s=round(dur, 3),
                segments=seg,
                usable=pid in info[gid]["usable"],
            )
        )
        print(f"{key} {gid} {dur:.0f} s", flush=True)
    (out / "clips.json").write_text(
        json.dumps([dict(key=c["key"], duration_s=c["duration_s"]) for c in clips], indent=1)
    )
    man.parent.mkdir(parents=True, exist_ok=True)
    games_rec = {
        g: {k: v for k, v in i.items() if k not in ("usable", "poss")} for g, i in info.items()
    }
    man.write_text(
        json.dumps(
            dict(
                created=datetime.now(UTC).isoformat(timespec="seconds"),
                seed=SET_SEED,
                n=SET_N,
                n_tune=0,
                team=a.team,
                margin_s=a.margin,
                games=games_rec,
                pool=len(pool),
                clips=clips,
            ),
            indent=1,
        )
    )
    print(f"manifest: {man}")


def cmd_tap(a) -> None:
    clips = json.loads((a.dir / "action_tap/clips.json").read_text())
    serve_review(TapApp(clips, a.dir / "action_tap", LabelStore(a.game_id), a.labeler), a.port)


def cmd_score(a) -> None:
    man = json.loads(manifest_path(a.game_id).read_text())
    store = LabelStore(a.game_id)
    taps = store.latest(MODE)
    guard = store.dir / "action_tap_test_scored.json"
    if a.split == "test":
        if guard.exists():
            raise SystemExit(f"the test split was scored already: {guard}")
        if git("status", "--porcelain"):
            raise SystemExit("commit the frozen detector and config first (working tree not clean)")
    pred = pd.read_parquet(a.pred)
    try:
        rows, usable = split_rows(man["clips"], taps, pred, a.split)
    except LabelError as e:
        raise SystemExit(str(e)) from None
    # all drawn possessions, and the usable ones among them, in the same (single) run
    res = dict(
        all_possessions=score_taps(rows, a.window),
        usable_only=score_taps([r for r, ok in zip(rows, usable, strict=True) if ok], a.window),
    )
    print(json.dumps(res, indent=1, default=float))
    if a.split == "test":
        head = git("rev-parse", "HEAD")
        rec = dict(
            scored=datetime.now(UTC).isoformat(timespec="seconds"),
            commit=head,
            pred_sha256=sha256(Path(a.pred)),
            result=res,
        )
        guard.write_text(json.dumps(rec, indent=1, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["render", "render-set", "tap", "score"])
    ap.add_argument("--set", help="name of a multi-game set (render-set)")
    ap.add_argument("--games", help="game_id:dir,game_id:dir (render-set)")
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--video", type=Path)
    ap.add_argument("--game-id", default="g1")
    ap.add_argument("--team", default="team_light")
    ap.add_argument("--margin", type=float, default=2.0, help="seconds before and after")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--labeler", default="me")
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--split", choices=["tune", "test"])
    ap.add_argument("--pred", type=Path)
    ap.add_argument("--window", type=float, default=1.0)
    a = ap.parse_args()
    cmds = {"render": cmd_render, "render-set": cmd_render_set, "tap": cmd_tap}
    (cmds | {"score": cmd_score})[a.cmd](a)


if __name__ == "__main__":
    main()
