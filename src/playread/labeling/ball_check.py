"""Ball check: pick the pictures to ask about and score the yes/no answers (no OpenCV here).

See scripts/ball_check.py for the session itself.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BOX = ["x0", "y0", "x1", "y1"]
SAME_PX = 8.0  # two sources' spots closer than this are the same question
THRESHOLDS = (0.05, 0.15, 0.3, 0.5)


def live_frames(runs: pd.DataFrame, fps: float) -> pd.DataFrame:
    out = [
        pd.DataFrame(
            {
                "frame": np.arange(int(r.t0 * fps), int(r.t1 * fps)),
                "stretch": k,
                "half": 1 if r.period <= 2 else 2,
            }
        )
        for k, r in enumerate(runs.itertuples())
    ]
    return pd.concat(out, ignore_index=True)


def spaced_sample(frames: np.ndarray, n: int, gap: int, rng) -> list[int]:
    out: list[int] = []
    for f in rng.permutation(frames):
        if len(out) == n:
            break
        if all(abs(int(f) - g) >= gap for g in out):
            out.append(int(f))
    return out


def eval_items(frames: list[int], sources: dict[str, pd.DataFrame]) -> list[dict]:
    items = []
    for f in frames:
        spots: list[dict] = []
        for name, d in sources.items():
            c = d[d["frame"] == f]
            if c.empty:
                continue
            r = c.loc[c["conf"].idxmax()]
            cx, cy = (r["x0"] + r["x1"]) / 2, (r["y0"] + r["y1"]) / 2
            for s in spots:
                if np.hypot(s["cx"] - cx, s["cy"] - cy) <= SAME_PX:
                    s["sources"][name] = round(float(r["conf"]), 4)
                    break
            else:
                box = {k: round(float(r[k]), 1) for k in BOX}
                spots.append(dict(cx=cx, cy=cy, sources={name: round(float(r["conf"]), 4)}, **box))
        for s in spots:
            del s["cx"], s["cy"]
            items.append(dict(set="eval", frame=int(f), **s))
    return items


def scores(
    items: list[dict],
    frames: list[int],
    answers: dict[str, dict],
    thresholds=THRESHOLDS,
) -> dict:
    """Per source: share of the sampled eval frames (with or without a candidate) whose top
    candidate is a ball, above each threshold, and its precision among the answered ones."""
    ans = {k: r["labels"]["ball"] for k, r in answers.items()}
    ev = [i for i in items if i["set"] == "eval"]
    names = sorted({n for i in ev for n in i["sources"]})
    out = {"eval_frames": len(frames), "answered": sum(i["key"] in ans for i in ev)}
    for name in names:
        mine = [(i["sources"][name], ans.get(i["key"])) for i in ev if name in i["sources"]]
        row = {}
        for t in thresholds:
            m = [a for c, a in mine if c >= t and a is not None]
            yes, no = m.count("yes"), m.count("no")
            row[f"conf>={t}"] = dict(
                found_share=round(yes / len(frames), 3) if frames else None,
                precision=round(yes / (yes + no), 3) if yes + no else None,
                yes=yes,
                no=no,
                unclear=m.count("unclear"),
            )
        out[name] = row
    tr = [ans.get(i["key"]) for i in items if i["set"] == "train"]
    out["train"] = {k: tr.count(k) for k in ("yes", "no", "unclear")}
    return out


def rescore(
    items: list[dict],
    frames: list[int],
    answers: dict[str, dict],
    cands: pd.DataFrame,
    thresholds=THRESHOLDS,
) -> dict:
    """A model that was not in the session, judged with the answers already given: its top
    candidate in each eval frame takes the answer of an asked spot within SAME_PX in that
    frame; one with no such spot is "unasked" (not counted as found, and reported)."""
    ans = {k: r["labels"]["ball"] for k, r in answers.items()}
    asked: dict[int, list[tuple[float, float, str | None]]] = {}
    for i in items:
        if i["set"] == "eval":
            cx, cy = (i["x0"] + i["x1"]) / 2, (i["y0"] + i["y1"]) / 2
            asked.setdefault(i["frame"], []).append((cx, cy, ans.get(i["key"])))
    c = cands[cands["frame"].isin(frames)]
    top = c.loc[c.groupby("frame")["conf"].idxmax()] if len(c) else c
    mine = []
    for r in top.itertuples():
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        hit = [a for x, y, a in asked.get(r.frame, []) if np.hypot(x - cx, y - cy) <= SAME_PX]
        mine.append((r.conf, hit[0] if hit else "unasked"))
    out = {"eval_frames": len(frames)}
    for t in thresholds:
        m = [a for conf, a in mine if conf >= t and a is not None]
        yes, no = m.count("yes"), m.count("no")
        out[f"conf>={t}"] = dict(
            found_share=round(yes / len(frames), 3) if frames else None,
            precision=round(yes / (yes + no), 3) if yes + no else None,
            yes=yes,
            no=no,
            unclear=m.count("unclear"),
            unasked=m.count("unasked"),
        )
    return out
