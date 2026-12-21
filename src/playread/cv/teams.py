"""Team assignment baseline: jersey color of the torso crop, k-means (teams + referees),
majority vote per track. Replace with crop embeddings (SigLIP) + UMAP + k-means (roadmap)."""

from __future__ import annotations

import cv2
import numpy as np


def torso_color(frame: np.ndarray, box) -> np.ndarray:
    """Median Lab color of the upper-middle part of a player box (jersey, not shorts/legs;
    the median ignores the floor / background showing through a loose box)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    h, w = y1 - y0, x1 - x0
    crop = frame[y0 + int(0.2 * h) : y0 + int(0.5 * h), x0 + int(0.25 * w) : x1 - int(0.25 * w)]
    if crop.size == 0:
        return np.full(3, np.nan)
    return np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)


def cluster_teams(colors: np.ndarray, k: int = 3, seed: int = 0) -> np.ndarray:
    """k-means on Lab torso colors. With k=3 (two teams + referees, who are also "person"
    detections): the two largest clusters are the teams, 0 = lighter, 1 = darker; the
    smallest cluster gets 2 (referees). -1 where the color is unknown."""
    ok = ~np.isnan(colors).any(axis=1)
    labels = np.full(len(colors), -1)
    if ok.sum() < k:
        return labels
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    cv2.setRNGSeed(seed)
    _, lab, centers = cv2.kmeans(
        colors[ok].astype(np.float32), k, None, crit, 5, cv2.KMEANS_PP_CENTERS
    )
    lab = lab.ravel()
    by_size = np.argsort(-np.bincount(lab, minlength=k))
    teams = sorted(by_size[:2], key=lambda c: -centers[c, 0])  # lighter first
    remap = {int(teams[0]): 0, int(teams[1]): 1} | {int(c): 2 for c in by_size[2:]}
    labels[ok] = [remap[int(c)] for c in lab]
    return labels


def vote_per_track(track_ids: np.ndarray, labels: np.ndarray) -> dict[int, int]:
    out = {}
    for t in np.unique(track_ids):
        lab = labels[(track_ids == t) & (labels >= 0)]
        out[int(t)] = int(np.bincount(lab).argmax()) if len(lab) else -1
    return out


def second_colour(white: np.ndarray, colours: dict[str, np.ndarray], max_white: float = 0.2) -> str:
    """Which jersey colour the non-white team wears in this game: the colour (e.g. "black",
    "red") with the largest mean share over the readings that are not white-ish. Paulistano's
    red shirts read as neither white nor black, so a fixed black side lost them."""
    w = np.asarray(white, float)
    other = np.isfinite(w) & (w < max_white)
    if not other.any():
        return "black" if "black" in colours else next(iter(colours))
    return max(colours, key=lambda k: float(np.nanmean(np.asarray(colours[k], float)[other])))


def teams_from_jersey(
    visible: np.ndarray, white: np.ndarray, black: np.ndarray, split: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """White team against the other team from `cv.appearance` readings -> (label 0 white /
    1 other / -1 no reading, weight). `black` is the share of the other team's colour (black,
    or whichever `second_colour` picks). The weight grows with the visible share of the torso
    and with how clear the reading is, so a half-covered player hardly votes."""
    s = np.asarray(white, float) - np.asarray(black, float) - split
    ok = np.isfinite(s)
    label = np.where(ok, np.where(s > 0, 0, 1), -1)
    return label, np.where(ok, np.asarray(visible, float) * np.abs(np.nan_to_num(s)), 0.0)
