"""Score the current predictions against hand labels (latest label per item).

Predictions are always recomputed from the current analysis, never taken from the label
file, so the numbers follow the code/config at evaluation time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from playread.plays.possessions import CLASSIFIED

HZ = 25
LABELED_TYPES = (*CLASSIFIED, "backcourt")


@dataclass
class PossessionEval:
    n: int  # labelled (not unclear) possessions with a prediction
    accuracy: float  # on the labelled sample
    weighted_accuracy: float  # re-weighted to the game's predicted-type mix
    confusion: pd.DataFrame  # rows = label, cols = prediction
    per_type: pd.DataFrame  # precision / recall / support per type (on the sample)
    defense_set: dict  # timing error of the defense-set detector
    screens: dict  # ball-screen recall / precision over labelled possessions


@dataclass
class PnrEval:
    n: int
    precision: float  # real PnRs among detected (yes / (yes + no))
    n_unclear: int
    coverage_counts: pd.Series
    outcome_counts: pd.Series


def _records(latest: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for key, rec in latest.items():
        rows.append({"key": key, "source": rec.get("source", "tool"), **rec["labels"]})
    return pd.DataFrame(rows)


def match_frames(truth: list[int], pred: list[int], tol: int) -> int:
    """Greedy one-to-one matching of frame lists within `tol` frames; returns matches."""
    used = set()
    hits = 0
    for t in sorted(truth):
        best, best_d = None, tol + 1
        for j, p in enumerate(pred):
            if j not in used and abs(p - t) <= tol and abs(p - t) < best_d:
                best, best_d = j, abs(p - t)
        if best is not None:
            used.add(best)
            hits += 1
    return hits


def evaluate_possessions(
    latest: dict[str, dict], poss: pd.DataFrame, screens: pd.DataFrame, screen_tol_s: float = 1.0
) -> PossessionEval:
    lab = _records(latest)
    if lab.empty:
        raise ValueError("no possession labels")
    lab["possession_id"] = lab["key"].str.removeprefix("p").astype(int)
    p = poss.set_index("possession_id")
    lab = lab[lab["possession_id"].isin(p.index)].copy()
    lab["pred"] = p.loc[lab["possession_id"], "possession_type"].to_numpy()
    typed = lab[(lab["possession_type"] != "unclear") & lab["pred"].isin(LABELED_TYPES)]

    conf = pd.crosstab(typed["possession_type"], typed["pred"]).reindex(
        index=list(LABELED_TYPES), columns=list(LABELED_TYPES), fill_value=0
    )
    correct = typed["possession_type"] == typed["pred"]
    # Items were sampled stratified by predicted type: weight = population / labelled count.
    population = poss["possession_type"].value_counts()
    w = typed["pred"].map(population) / typed["pred"].map(typed["pred"].value_counts())
    per_type = pd.DataFrame(
        {
            "precision": [
                correct[typed["pred"] == t].mean() if (typed["pred"] == t).any() else np.nan
                for t in LABELED_TYPES
            ],
            "recall": [
                correct[typed["possession_type"] == t].mean()
                if (typed["possession_type"] == t).any()
                else np.nan
                for t in LABELED_TYPES
            ],
            "labelled": [int((typed["possession_type"] == t).sum()) for t in LABELED_TYPES],
            "predicted": [int((typed["pred"] == t).sum()) for t in LABELED_TYPES],
        },
        index=list(LABELED_TYPES),
    )

    tool = lab[lab["source"] == "tool"]  # review imports carry no frame marks
    ds = _defense_set_eval(tool, p)
    sc = _screen_eval(tool, screens, int(screen_tol_s * HZ))
    return PossessionEval(
        n=len(typed),
        accuracy=float(correct.mean()) if len(typed) else np.nan,
        weighted_accuracy=float((w * correct).sum() / w.sum()) if len(typed) else np.nan,
        confusion=conf,
        per_type=per_type,
        defense_set=ds,
        screens=sc,
    )


def _defense_set_eval(tool: pd.DataFrame, p: pd.DataFrame) -> dict:
    if tool.empty:
        return {"n": 0}
    pred = p.loc[tool["possession_id"], "defense_set_frame"].to_numpy()
    lab_f = tool["defense_set_frame"].to_numpy()
    never = tool["defense_never_set"].fillna(False).astype(bool).to_numpy()
    both = np.array([pd.notna(a) and pd.notna(b) for a, b in zip(lab_f, pred, strict=True)])
    err = np.array(
        [(float(b) - float(a)) / HZ for a, b in zip(lab_f[both], pred[both], strict=True)]
    )
    pred_none = np.array([pd.isna(b) for b in pred])
    return {
        "n": int(both.sum()),
        "median_abs_error_s": float(np.median(np.abs(err))) if len(err) else np.nan,
        "median_signed_error_s": float(np.median(err)) if len(err) else np.nan,
        "within_1s": float(np.mean(np.abs(err) <= 1.0)) if len(err) else np.nan,
        "labelled_never_pred_set": int((never & ~pred_none).sum()),
        "labelled_set_pred_never": int((pd.notna(lab_f) & pred_none).sum()),
    }


def _screen_eval(tool: pd.DataFrame, screens: pd.DataFrame, tol: int) -> dict:
    if tool.empty:
        return {"n_possessions": 0}
    ball = screens[screens["on_ball"].astype(bool)]
    n_true = n_pred = hits = 0
    for r in tool.itertuples():
        truth = list(r.ball_screens) if isinstance(r.ball_screens, list) else []
        pred = [int(f) for f in ball.loc[ball["possession_id"] == r.possession_id, "frame"]]
        n_true += len(truth)
        n_pred += len(pred)
        hits += match_frames(truth, pred, tol)
    return {
        "n_possessions": len(tool),
        "labelled": n_true,
        "detected": n_pred,
        "matched": hits,
        "recall": hits / n_true if n_true else np.nan,
        "precision": hits / n_pred if n_pred else np.nan,
        "tolerance_s": tol / HZ,
    }


def evaluate_pnrs(latest: dict[str, dict]) -> PnrEval:
    lab = _records(latest)
    if lab.empty:
        raise ValueError("no PnR labels")
    yes, no = int((lab["is_pnr"] == "yes").sum()), int((lab["is_pnr"] == "no").sum())
    real = lab[lab["is_pnr"] == "yes"]
    return PnrEval(
        n=len(lab),
        precision=yes / (yes + no) if yes + no else np.nan,
        n_unclear=int((lab["is_pnr"] == "unclear").sum()),
        coverage_counts=real["coverage"].value_counts(dropna=False),
        outcome_counts=real["outcome"].value_counts(dropna=False),
    )
