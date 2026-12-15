"""Multi-object tracking metrics: CLEAR-MOT (MOTA, ID switches, fragmentations) and IDF1.

Pure numpy / scipy (no new dependency), checked against hand-computed cases in
tests/test_mot_eval.py. Ground truth and predictions are DataFrames with `frame`, `id` and
either a box (`x0, y0, x1, y1`, image pixels, matched by IoU) or a position (`x, y`, e.g.
court meters, matched by distance).

Definitions follow Bernardin & Stiefelhagen (2008, CLEAR-MOT) and Ristani et al. (2016,
IDF1):
- per frame, a GT object keeps its previous prediction if they still match; the remaining
  pairs are assigned by the Hungarian algorithm on the similarity;
- an ID switch is a GT object matched to a different prediction id than the last time it
  was matched; a fragmentation is a GT trajectory that is lost and later matched again;
- IDF1 matches whole GT trajectories to whole predicted trajectories (one-to-one, maximising
  the frames where they match), so it rewards keeping one id for one person.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

BOX = ["x0", "y0", "x1", "y1"]
POS = ["x", "y"]


def read_mot(path: Path | str, *, keep_ignored: bool = False) -> pd.DataFrame:
    """MOT 1.1 ground truth (CVAT export `gt/gt.txt`): `frame, id, left, top, w, h,
    not_ignored, class, visibility`. Returns frame, id, x0, y0, x1, y1, visibility."""
    cols = ["frame", "id", "left", "top", "w", "h", "not_ignored", "cls", "visibility"]
    df = pd.read_csv(path, header=None)
    df = df.iloc[:, : len(cols)]
    df.columns = cols[: df.shape[1]]
    if "not_ignored" in df and not keep_ignored:
        df = df[df["not_ignored"] != 0]
    out = pd.DataFrame(
        {
            "frame": df["frame"].astype(int),
            "id": df["id"].astype(str),
            "x0": df["left"].astype(float),
            "y0": df["top"].astype(float),
            "x1": (df["left"] + df["w"]).astype(float),
            "y1": (df["top"] + df["h"]).astype(float),
        }
    )
    if "visibility" in df:
        out["visibility"] = df["visibility"].astype(float).to_numpy()
    return out.reset_index(drop=True)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def _similarity(g: pd.DataFrame, p: pd.DataFrame, mode: str, thr: float):
    """(match mask, cost) for one frame. Cost is lower = better, for the assignment and MOTP:
    1 - IoU for boxes, distance for positions."""
    if mode == "iou":
        s = iou_matrix(g[BOX].to_numpy(), p[BOX].to_numpy())
        return s >= thr, 1.0 - s
    d = np.linalg.norm(g[POS].to_numpy()[:, None, :] - p[POS].to_numpy()[None, :, :], axis=2)
    return d <= thr, d


def mot_metrics(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    *,
    mode: str = "iou",
    thr: float = 0.5,
    fps: float | None = None,
) -> dict:
    """CLEAR-MOT + IDF1. `mode` "iou" (boxes, match if IoU >= thr) or "dist" (positions,
    match if distance <= thr). `fps` (frames per second of the `frame` numbering) adds ID
    switches per minute."""
    if mode not in ("iou", "dist"):
        raise ValueError("mode must be 'iou' or 'dist'")
    gt = gt.assign(id=gt["id"].astype(str))
    pred = pred.assign(id=pred["id"].astype(str))
    gt_ids = sorted(gt["id"].unique())
    pr_ids = sorted(pred["id"].unique())
    gi = {k: i for i, k in enumerate(gt_ids)}
    pi = {k: i for i, k in enumerate(pr_ids)}
    overlap = np.zeros((len(gt_ids), len(pr_ids)))  # IDF1: frames where (g, p) match
    last_match: dict[str, str] = {}  # gt id -> pred id at its last matched frame
    was_tracked: dict[str, bool] = {}  # gt id -> matched in the previous frame it appeared
    matched_frames = dict.fromkeys(gt_ids, 0)
    tp = fp = fn = idsw = frag = 0
    cost_sum = 0.0
    frames = sorted(set(gt["frame"]) | set(pred["frame"]))
    g_by = dict(tuple(gt.groupby("frame")))
    p_by = dict(tuple(pred.groupby("frame")))
    empty_g, empty_p = gt.iloc[:0], pred.iloc[:0]
    for f in frames:
        g = g_by.get(f, empty_g)
        p = p_by.get(f, empty_p)
        if len(g) == 0:
            fp += len(p)
            continue
        if len(p) == 0:
            fn += len(g)
            for k in g["id"]:
                was_tracked[k] = False
            continue
        ok, cost = _similarity(g, p, mode, thr)
        gid, pid = g["id"].to_numpy(), p["id"].to_numpy()
        for a, b in zip(*np.nonzero(ok), strict=True):
            overlap[gi[gid[a]], pi[pid[b]]] += 1
        pairs: list[tuple[int, int]] = []
        used_g, used_p = set(), set()
        p_index = {k: j for j, k in enumerate(pid)}
        for a, k in enumerate(gid):  # keep last frame's correspondences when still valid
            j = p_index.get(last_match.get(k, ""), None)
            if was_tracked.get(k) and j is not None and ok[a, j] and j not in used_p:
                pairs.append((a, j))
                used_g.add(a)
                used_p.add(j)
        rest_g = [a for a in range(len(g)) if a not in used_g]
        rest_p = [j for j in range(len(p)) if j not in used_p]
        if rest_g and rest_p:
            c = np.where(ok[np.ix_(rest_g, rest_p)], cost[np.ix_(rest_g, rest_p)], 1e9)
            r, s = linear_sum_assignment(c)
            pairs += [(rest_g[a], rest_p[b]) for a, b in zip(r, s, strict=True) if c[a, b] < 1e9]
        matched_g = {a for a, _ in pairs}
        for a, j in pairs:
            k = gid[a]
            if k in last_match and last_match[k] != pid[j]:
                idsw += 1
            if k in last_match and not was_tracked.get(k, False):
                frag += 1  # tracked before, lost, tracked again
            last_match[k] = pid[j]
            was_tracked[k] = True
            matched_frames[k] += 1
            cost_sum += cost[a, j]
        for a, k in enumerate(gid):
            if a not in matched_g:
                was_tracked[k] = False
        tp += len(pairs)
        fp += len(p) - len(pairs)
        fn += len(g) - len(pairs)

    n_gt, n_pred = len(gt), len(pred)
    if overlap.size:
        r, c = linear_sum_assignment(-overlap)
        idtp = float(overlap[r, c].sum())
    else:
        idtp = 0.0
    gt_len = gt.groupby("id").size()
    cover = np.array([matched_frames[k] / gt_len[k] for k in gt_ids]) if gt_ids else np.empty(0)
    out = {
        "gt_objects": n_gt,
        "pred_objects": n_pred,
        "gt_ids": len(gt_ids),
        "pred_ids": len(pr_ids),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "id_switches": idsw,
        "fragmentations": frag,
        "mota": 1.0 - (fn + fp + idsw) / n_gt if n_gt else float("nan"),
        "motp": cost_sum / tp if tp else float("nan"),  # mean (1 - IoU) or mean distance
        "idtp": idtp,
        "idf1": 2 * idtp / (n_gt + n_pred) if (n_gt + n_pred) else float("nan"),
        "idp": idtp / n_pred if n_pred else float("nan"),
        "idr": idtp / n_gt if n_gt else float("nan"),
        "mostly_tracked": float(np.mean(cover >= 0.8)) if len(cover) else float("nan"),
        "mostly_lost": float(np.mean(cover < 0.2)) if len(cover) else float("nan"),
        "frames": len(frames),
    }
    if fps:
        minutes = (max(frames) - min(frames) + 1) / fps / 60 if frames else 0
        out["id_switches_per_min"] = idsw / minutes if minutes else float("nan")
    return out


def tracker_predictions(
    dets: pd.DataFrame, tracker: str, classes: tuple[str, ...] = ("player",)
) -> pd.DataFrame:
    """Predicted tracks from the CV detection cache (`cache/dets.parquet`: frame, cls,
    x0..y1, trk_<tracker>); untracked boxes (id -1) are dropped."""
    col = f"trk_{tracker}"
    d = dets[dets["cls"].isin(classes) & (dets[col] >= 0)]
    return pd.DataFrame(
        {
            "frame": d["frame"].astype(int).to_numpy(),
            "id": d[col].astype(str).to_numpy(),
            **{c: d[c].astype(float).to_numpy() for c in BOX},
        }
    )
