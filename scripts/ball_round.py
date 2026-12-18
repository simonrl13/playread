"""Ball round: automatic ball labels from the ball's path, one training set per half of the game.

    uv run --no-sync python scripts/ball_round.py dataset --dir data/interim/cv/<id> \
        --video data/raw/video/<id>/full.mp4 --balls data/interim/cv/<id>/ball/det_r1.parquet \
        --name ball_a
    uv run --no-sync python scripts/ball_round.py train --name ball_a --base <weights>
    # several games: one dataset per game, then one training set per half
    uv run --no-sync python scripts/ball_round.py merge --name ball_c --parts ball_c_g1 ball_c_g5
    uv run --no-sync python scripts/ball_round.py infer --dir ... --video ... --name ball_a

`dataset` writes data/interim/datasets/<name>_h1 and _h2 (frames stay on this machine).
`infer` runs the half-1 model on half 2 and the other way round (cross-fitting), so no frame
is scored by a model that trained on it, and writes <dir>/ball/<name>.parquet.
"""

from __future__ import annotations

import argparse
import queue
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from playread.config import from_dict, load_yaml
from playread.cv.ball_labels import BOX, BallChainConfig, label_chain

DATA = Path("data/interim/datasets")


def half_of(runs: pd.DataFrame) -> np.ndarray:
    return np.where(runs["period"] <= 2, 1, 2)


def labels(balls: pd.DataFrame, runs: pd.DataFrame, fps: float, cfg: BallChainConfig):
    out = []
    for k, r in enumerate(runs.itertuples()):
        c = balls[balls["frame"].between(int(r.t0 * fps), int(r.t1 * fps) - 1)]
        out.append(label_chain(c, cfg).assign(stretch=k, half=1 if r.period <= 2 else 2))
    return pd.concat(out, ignore_index=True)


def spaced(frames: np.ndarray, n: int, step: int, rng, taken: set) -> list[int]:
    out = []
    for f in rng.permutation(frames):
        if len(out) == n:
            break
        if not any(f + d in taken for d in range(-step + 1, step)):
            out.append(int(f))
            taken.add(int(f))
    return out


def save_frames(video: str, want: dict[int, list[tuple[Path, str]]], workers: int = 3) -> None:
    """want: frame -> [(image path, label text)]. Decodes forward in parallel chunks."""
    frames = sorted(want)
    q: queue.Queue = queue.Queue()
    for part in np.array_split(frames, workers * 4):
        q.put(part)

    def work() -> None:
        cap = cv2.VideoCapture(video)
        while True:
            try:
                part = q.get_nowait()
            except queue.Empty:
                return
            pos = -(10**9)
            for f in part:
                if not 0 <= f - pos < 300:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
                    pos = f
                while pos < f:
                    cap.grab()
                    pos += 1
                ok, img = cap.read()
                pos += 1
                if ok:
                    for path, text in want[int(f)]:
                        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        lab = path.parents[1] / "labels" / f"{path.stem}.txt"
                        lab.write_text(text)

    ts = [threading.Thread(target=work) for _ in range(workers)]
    [t.start() for t in ts]
    [t.join() for t in ts]


def cmd_dataset(a, cfg) -> None:
    cap = cv2.VideoCapture(a.video)
    fps, w, h = (cap.get(p) for p in (5, 3, 4))
    runs, balls = pd.read_csv(a.dir / "clock/runs.csv"), pd.read_parquet(a.balls)
    lab = labels(balls, runs, fps, from_dict(BallChainConfig, cfg["chain"]))
    lab.to_parquet(a.dir / f"ball/{a.name}_labels.parquet")
    c, rng, want = cfg["dataset"], np.random.default_rng(0), {}
    sure = lab[lab["kind"] != "open"]
    if a.answers:  # "yes" adds a ball, "no" adds nothing: the frame may hold a ball elsewhere
        sure = pd.concat([sure, pd.read_parquet(a.answers)], ignore_index=True)
    m = balls.merge(lab[["frame", "x0", "y0", "kind"]], how="left", on=["frame", "x0", "y0"])
    off = m[m["kind"].isna() & (m["conf"] >= c["confusing_conf"])]["frame"]
    for half in (1, 2):
        d = sure[sure["half"] == half]
        anchor = d.loc[d["kind"] == "anchor", "frame"]
        taken: set = set()
        pick = d.loc[d["kind"] == "yes", "frame"].tolist()
        for pool, n in (
            (d.loc[d["kind"] == "weak", "frame"], c["weak"]),
            (anchor[anchor.isin(off)], c["confusing"]),
            (anchor, c["anchor"]),
        ):
            pick += spaced(pool.to_numpy(), n, c["min_step"], rng, taken)
        st = d["stretch"].unique()
        val = set(rng.choice(st, max(1, int(len(st) * c["val_share"])), replace=False))
        root = DATA / f"{a.name}_h{half}"
        by = d.drop_duplicates("frame").set_index("frame")
        n_split = {"train": 0, "valid": 0}
        for s in n_split:
            for sub in ("images", "labels"):
                (root / s / sub).mkdir(parents=True, exist_ok=True)
        for f in dict.fromkeys(pick):
            r = by.loc[f]
            s = "valid" if r["stretch"] in val else "train"
            n_split[s] += 1
            x0, y0, x1, y1 = (float(r[k]) for k in BOX)
            box = ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)
            text = "0 " + " ".join(f"{v:.6f}" for v in box) + "\n"
            want.setdefault(int(f), []).append((root / s / "images" / f"f{f:07d}.jpg", text))
        yaml = f"path: {root.resolve().as_posix()}\ntrain: train/images\nval: valid/images\n"
        (root / "data.yaml").write_text(yaml + "names:\n  0: ball\n")
        print(f"half {half}: {n_split}", flush=True)
    save_frames(a.video, want)


def cmd_merge(a, cfg) -> None:
    """One training set per half from several games' datasets (same half in every game), so
    the cross-fitting holds across games: the half-1 model never sees a half-2 frame."""
    for half in (1, 2):
        roots = [(DATA / f"{p}_h{half}").resolve().as_posix() for p in a.parts]
        for r in roots:
            if not Path(r, "data.yaml").exists():
                raise SystemExit(f"missing dataset {r}")
        root = DATA / f"{a.name}_h{half}"
        root.mkdir(parents=True, exist_ok=True)
        tr = "\n".join(f"  - {r}/train/images" for r in roots)
        va = "\n".join(f"  - {r}/valid/images" for r in roots)
        (root / "data.yaml").write_text(f"train:\n{tr}\nval:\n{va}\nnames:\n  0: ball\n")
        print(f"{root / 'data.yaml'}: {len(roots)} games", flush=True)


def cmd_train(a, cfg) -> None:
    from playread.cv.detector import train_ultralytics  # noqa: PLC0415

    for half in (1, 2):
        name = f"{a.name}_h{half}"
        results = Path("models/runs", name, "results.csv")
        if a.resume and results.exists():
            done = len(pd.read_csv(results)) >= cfg["train"]["epochs"]
            if done:  # finished in an earlier run
                print(f"{name}: already trained", flush=True)
                continue
        best = train_ultralytics(
            DATA / name / "data.yaml",
            a.base,
            "models/runs",
            name,
            resume=a.resume and results.exists(),
            **cfg["train"],
        )
        print(f"{name}: {best}", flush=True)


def cmd_infer(a, cfg) -> None:
    runs = pd.read_csv(a.dir / "clock/runs.csv")
    half, parts = half_of(runs), []
    for h in (1, 2):
        sel = a.dir / f"ball/runs_h{h}.csv"
        runs[half == h].to_csv(sel, index=False)
        out = a.dir / f"ball/{a.name}_on_h{h}.parquet"
        weights = f"models/runs/{a.name}_h{3 - h}/weights/best.pt"
        cmd = [sys.executable, "scripts/ball_pass.py", "--video", a.video, "--runs", str(sel)]
        cmd += ["--weights", weights, "--out", str(out), "--imgsz", str(cfg["train"]["imgsz"])]
        subprocess.run([*cmd, "--ball-only"], check=True)  # noqa: S603 - fixed arguments, no shell
        parts.append(pd.read_parquet(out))
    pd.concat(parts).sort_values(["frame", "conf"]).to_parquet(
        a.dir / f"ball/{a.name}.parquet", index=False
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["dataset", "merge", "train", "infer"])
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--video")
    ap.add_argument("--balls", type=Path)
    ap.add_argument("--answers", type=Path, help="balls confirmed by hand (kind = yes)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default="models/runs/det_r1/weights/best.pt")
    ap.add_argument("--parts", nargs="+", help="merge: dataset names, one per game")
    ap.add_argument("--config", default="ball_round", help="configs/<name>.yaml")
    ap.add_argument("--resume", action="store_true", help="train: carry on from last.pt")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    cmds = {"dataset": cmd_dataset, "merge": cmd_merge, "train": cmd_train, "infer": cmd_infer}
    cmds[a.cmd](a, cfg)


if __name__ == "__main__":
    main()
