"""Build game-clock glyph templates from the footage (training games only), in two steps.

    # 1. sample frames, cut glyphs from the clock / period boxes, cluster, write a contact sheet
    uv run python scripts/clock_templates.py sheet --videos data/raw/video/<g1>/full.mp4 \
        data/raw/video/<g2>/full.mp4 --out data/interim/cv/clock
    # 2. look at glyphs.png and name each cluster row (x = not a character)
    uv run python scripts/clock_templates.py label --out data/interim/cv/clock \
        --labels 3,P,6,1,x,3,4,4,2,7,0,1,2,9,x,8,0,5,x,x,x,x,P,1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from playread.cv.scoreboard import GLYPH, ClockConfig, glyphs


def sheet(videos: list[str], out: Path, n_per_video: int, k: int) -> None:
    cfg, vs = ClockConfig(), []
    for v in videos:
        cap = cv2.VideoCapture(v)
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        for t in np.linspace(300, dur - 300, n_per_video):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, img = cap.read()
            if ok:
                for box in (cfg.clock_box, cfg.period_box):
                    vs += [g for _, g in glyphs(img, box, cfg) if g is not None]
        cap.release()
    V = np.array(vs, np.float32)
    cv2.setRNGSeed(0)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    _, lab, _ = cv2.kmeans(V, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    lab = lab.ravel()
    rows = []
    for c in range(k):
        tiles = [
            cv2.resize(
                (x.reshape(GLYPH[1], GLYPH[0]) * 255).astype(np.uint8),
                (30, 48),
                interpolation=cv2.INTER_NEAREST,
            )
            for x in V[lab == c][:12]
        ]
        tiles += [np.zeros((48, 30), np.uint8)] * (12 - len(tiles))
        row = np.hstack(
            [np.zeros((48, 40), np.uint8)] + [np.pad(t, ((0, 0), (0, 4))) for t in tiles]
        )
        cv2.putText(row, str(c), (2, 30), 0, 0.7, 255, 2)
        rows.append(np.pad(row, ((0, 4), (0, 0))))
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "glyphs.png"), np.vstack(rows))
    np.savez(out / "glyph_clusters.npz", V=V, lab=lab)
    print(f"{len(V)} glyphs in {k} clusters -> {out / 'glyphs.png'}")


def label(out: Path, labels: list[str], per_cluster: int) -> None:
    z = np.load(out / "glyph_clusters.npz")
    V, lab = z["V"], z["lab"]
    if len(labels) != lab.max() + 1:
        raise SystemExit(f"need {lab.max() + 1} labels, got {len(labels)}")
    rng = np.random.default_rng(0)
    G, L = [], []
    for c, name in enumerate(labels):
        idx = np.flatnonzero(lab == c)
        idx = rng.choice(idx, min(per_cluster, len(idx)), replace=False)
        G.append(V[idx])
        L += [name] * len(idx)
    np.savez(out / "templates.npz", glyphs=np.vstack(G), labels=np.array(L))
    print(f"{len(L)} templates: {sorted(set(L))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--videos", nargs="+", required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--n-per-video", type=int, default=200)
    s.add_argument("--k", type=int, default=24)
    lb = sub.add_parser("label")
    lb.add_argument("--out", type=Path, required=True)
    lb.add_argument("--labels", required=True)
    lb.add_argument("--per-cluster", type=int, default=30)
    a = ap.parse_args()
    if a.cmd == "sheet":
        sheet(a.videos, a.out, a.n_per_video, a.k)
    else:
        label(a.out, a.labels.split(","), a.per_cluster)


if __name__ == "__main__":
    main()
