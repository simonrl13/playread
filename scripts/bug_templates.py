"""Digit templates for the scorebug reader (playread.cv.scorebug), from saved crops.

    # 1. cut digits, cluster them, write a contact sheet
    uv run --no-sync python scripts/bug_templates.py sheet --crops <...>/bug_crops.npz --out <dir>
    # 2. look at bug_glyphs.png (left: shot clock, right: score) and name every row (x = noise)
    uv run --no-sync python scripts/bug_templates.py label --out <dir> \
        --shot 8,1,2,... --score 6,1,2,...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from playread.cv.scorebug import GLYPH, digit_glyphs

KEYS = {"shot": ["shot"], "score": ["score_left", "score_right"]}


def sheet(crops: Path, out: Path, n: int, k: int) -> None:
    z, rng, cols, save = np.load(crops), np.random.default_rng(0), [], {}
    for kind, keys in KEYS.items():
        v = []
        for key in keys:
            imgs = z[key]
            for i in rng.choice(len(imgs), min(n, len(imgs)), replace=False):
                v += digit_glyphs(imgs[i], kind) or []
        v = np.array(v, np.float32)
        cv2.setRNGSeed(0)
        _, lab, _ = cv2.kmeans(v, k, None, (3, 60, 1e-3), 5, cv2.KMEANS_PP_CENTERS)
        lab, rows = lab.ravel(), []
        for c in range(k):
            tiles = [(x.reshape(GLYPH[1], GLYPH[0]) * 255).astype(np.uint8) for x in v[lab == c]]
            tiles = [cv2.resize(x, (30, 45)) for x in tiles[:14]]
            tiles += [np.zeros((45, 30), np.uint8)] * (14 - len(tiles))
            row = np.hstack([np.zeros((45, 60), np.uint8), *tiles])
            cv2.putText(row, str(c), (2, 30), 0, 0.8, 255, 2)
            rows.append(row)
        cols.append(np.vstack(rows))
        save[kind] = np.stack([v[lab == c].mean(axis=0) for c in range(k)])
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "bug_glyphs.png"), np.hstack(cols))
    np.savez(out / "bug_clusters.npz", **save)
    print(f"-> {out / 'bug_glyphs.png'}")


def label(out: Path, names: dict[str, str]) -> None:
    z, save = np.load(out / "bug_clusters.npz"), {}
    for kind, s in names.items():
        lab = np.array([-1 if x == "x" else int(x) for x in s.split(",")])
        if len(lab) != len(z[kind]):
            raise SystemExit(f"{kind}: need {len(z[kind])} names, got {len(lab)}")
        save |= {f"{kind}_glyphs": z[kind], f"{kind}_labels": lab}
    np.savez(out / "bug_templates.npz", **save)
    print(f"-> {out / 'bug_templates.npz'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sheet", "label"])
    ap.add_argument("--crops", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2500, help="crops sampled per box")
    ap.add_argument("--k", type=int, default=22)
    ap.add_argument("--shot")
    ap.add_argument("--score")
    a = ap.parse_args()
    if a.cmd == "sheet":
        sheet(a.crops, a.out, a.n, a.k)
    else:
        label(a.out, {"shot": a.shot, "score": a.score})


if __name__ == "__main__":
    main()
