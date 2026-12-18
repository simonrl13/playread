"""Ball check: yes/no answers on ball pictures, for a blind measure and for training labels.

    # 1. pictures (stay in the gitignored data folder)
    uv run --no-sync python scripts/ball_check.py render --dir data/interim/cv/<id> \
        --video data/raw/video/<id>/full.mp4 \
        --source det_r1=<dir>/ball/det_r1.parquet --source ball_b=<dir>/ball/ball_b.parquet
    # 2. answer in the browser (local only): Y / N / U, Z = back; run it again to resume
    uv run --no-sync python scripts/ball_check.py review --dir data/interim/cv/<id> --game-id g1
    # 3. numbers, and the confirmed balls as training rows
    uv run --no-sync python scripts/ball_check.py score --dir data/interim/cv/<id> --game-id g1
    # 4. a later model, judged with the same answers (its unasked spots are counted apart)
    uv run --no-sync python scripts/ball_check.py rescore --dir ... --game-id g1 --source new=...

Two kinds of picture, shuffled together, with nothing on screen telling them apart:
- "eval": random live frames. For each frame, each source's most confident candidate is
  asked about (a spot two sources agree on is asked once). A frame where a source has no
  candidate counts as "not found" for that source. This judges model outputs: it gives the
  share of live frames where the source's best guess is the ball, and its precision. It is
  not a hand-labelled ground truth, so it is not recall in the strict sense.
- "train": uncertain spots of the last source (conf between --low and --high), for training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.cv.ball_labels import BOX
from playread.labeling.ball_check import eval_items, live_frames, rescore, scores, spaced_sample
from playread.labeling.review import BallCheckApp, serve_review
from playread.labeling.store import LabelStore

MODE = BallCheckApp.mode


def picture(img: np.ndarray, it: dict, out: Path, crop=(480, 270), scale=2) -> None:
    h, w = img.shape[:2]
    cx, cy = (it["x0"] + it["x1"]) / 2, (it["y0"] + it["y1"]) / 2
    x0 = int(np.clip(cx - crop[0] / 2, 0, w - crop[0]))
    y0 = int(np.clip(cy - crop[1] / 2, 0, h - crop[1]))
    c = cv2.resize(img[y0 : y0 + crop[1], x0 : x0 + crop[0]], None, fx=scale, fy=scale)
    r = max(it["x1"] - it["x0"], it["y1"] - it["y0"]) * scale / 2 + 14
    ctr = (int((cx - x0) * scale), int((cy - y0) * scale))
    cv2.circle(c, ctr, int(r), (0, 0, 0), 5, cv2.LINE_AA)
    cv2.circle(c, ctr, int(r), (60, 230, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out), c, [cv2.IMWRITE_JPEG_QUALITY, 90])


def cmd_render(a) -> None:
    out = a.dir / "ball_check"
    if (out / "items.json").exists() and not a.force:
        raise SystemExit(f"{out / 'items.json'} exists: answers belong to it (--force to redo)")
    out.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    live = live_frames(pd.read_csv(a.dir / "clock/runs.csv"), fps)
    where = live.set_index("frame")
    sources = {}
    for s in a.source:
        name, path = s.split("=", 1)
        d = pd.read_parquet(path)
        sources[name] = d[d["frame"].isin(where.index)]
    rng = np.random.default_rng(a.seed)
    ev = spaced_sample(live["frame"].to_numpy(), a.n_eval, int(fps), rng)
    items = eval_items(ev, sources)
    last = sources[list(sources)[-1]]
    top = last.loc[last.groupby("frame")["conf"].idxmax()]
    band = top[top["conf"].between(a.low, a.high, inclusive="left") & ~top["frame"].isin(ev)]
    tr = set(spaced_sample(band["frame"].to_numpy(), a.n_train, int(fps // 2), rng))
    for r in band[band["frame"].isin(tr)].itertuples():
        box = {k: round(float(getattr(r, k)), 1) for k in BOX}
        conf = {list(sources)[-1]: round(float(r.conf), 4)}
        items.append(dict(set="train", frame=int(r.frame), sources=conf, **box))
    for it in items:
        it["stretch"] = int(where.at[it["frame"], "stretch"])
        it["half"] = int(where.at[it["frame"], "half"])
    order = rng.permutation(len(items))
    items = [items[i] | {"key": f"b{n:03d}"} for n, i in enumerate(order)]
    by: dict[int, list[dict]] = {}
    for it in items:
        by.setdefault(it["frame"], []).append(it)
    for n, f in enumerate(sorted(by)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            raise SystemExit(f"could not read frame {f}")
        for it in by[f]:
            picture(img, it, out / f"{it['key']}.jpg")
        if (n + 1) % 50 == 0:
            print(f"{n + 1}/{len(by)} frames", flush=True)
    (out / "items.json").write_text(json.dumps(items, indent=1))
    (out / "eval_frames.json").write_text(json.dumps(sorted(ev)))
    n_ev = sum(i["set"] == "eval" for i in items)
    print(
        f"{len(items)} pictures: {n_ev} eval spots on {len(ev)} frames, {len(items) - n_ev} train"
    )


def cmd_review(a) -> None:
    out = a.dir / "ball_check"
    items = json.loads((out / "items.json").read_text())
    serve_review(BallCheckApp(items, out, LabelStore(a.game_id), a.labeler), a.port)


def cmd_score(a) -> None:
    out = a.dir / "ball_check"
    items = json.loads((out / "items.json").read_text())
    answers = LabelStore(a.game_id).latest(MODE)
    frames = json.loads((out / "eval_frames.json").read_text())
    print(json.dumps(scores(items, frames, answers), indent=1))
    yes = [i for i in items if answers.get(i["key"], {}).get("labels", {}).get("ball") == "yes"]
    rows = pd.DataFrame(
        [{k: i[k] for k in ("frame", *BOX, "stretch", "half")} | {"kind": "yes"} for i in yes]
    )
    rows.to_parquet(out / "answers_yes.parquet", index=False)
    print(f"{len(rows)} confirmed balls -> {out / 'answers_yes.parquet'}")


def cmd_rescore(a) -> None:
    out = a.dir / "ball_check"
    items = json.loads((out / "items.json").read_text())
    frames = json.loads((out / "eval_frames.json").read_text())
    answers = LabelStore(a.game_id).latest(MODE)
    res = {}
    for s in a.source:
        name, path = s.split("=", 1)
        res[name] = rescore(items, frames, answers, pd.read_parquet(path))
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["render", "review", "score", "rescore"])
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--video", type=Path)
    ap.add_argument("--source", action="append", default=[], help="name=candidates.parquet")
    ap.add_argument("--n-eval", type=int, default=150, help="random live frames")
    ap.add_argument("--n-train", type=int, default=200, help="uncertain spots of the last source")
    ap.add_argument("--low", type=float, default=0.1)
    ap.add_argument("--high", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--game-id", default="g1")
    ap.add_argument("--labeler", default="me")
    ap.add_argument("--port", type=int, default=8768)
    a = ap.parse_args()
    cmds = {"render": cmd_render, "review": cmd_review, "score": cmd_score, "rescore": cmd_rescore}
    cmds[a.cmd](a)


if __name__ == "__main__":
    main()
