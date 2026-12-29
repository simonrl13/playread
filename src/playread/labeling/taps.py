"""Action tapping for milestone 3 (local only): Simon watches a plain clip of a possession at
half speed and presses one key at the moment of each action. No detector output is shown.

Pre-registered scoring (docs/RESULTS.md, 2026-12-24): per action type, a tap and a detection
match when they are of the same type and at most `window_s` apart (one to one, closest pairs
first); taps of one type closer than `window_s` to the previous kept one are one tap (double
press), and so are detections. Precision, recall and F1 per type, pooled over all types, and
with pick-and-roll and off-ball screen pooled as "screen".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from playread.labeling.review import ReviewApp, wilson
from playread.labeling.schema import MAX_ELAPSED_S, LabelError

MODE = "action_tap"
# key -> action type; the order is the order on screen
ACTIONS = {
    "p": "pick_and_roll",
    "o": "off_ball_screen",
    "h": "handoff",
    "c": "cut",
    "i": "isolation",
}
TYPES = tuple(ACTIONS.values())
MAX_TAPS = 60


def draw_tap_set(ids, n: int, n_tune: int, seed: int) -> list[dict]:
    """Seeded random draw of `n` possession ids; the first `n_tune` drawn are for tuning, the
    rest for the test. -> [{possession_id, split, order}] in tapping order (shuffled again, so
    the split can't be guessed from the order)."""
    ids = np.sort(np.asarray(ids, int))
    if len(ids) < n:
        raise ValueError(f"only {len(ids)} possessions to draw {n} from")
    rng = np.random.default_rng(seed)
    pick = rng.permutation(ids)[:n]
    split = {int(p): ("tune" if i < n_tune else "test") for i, p in enumerate(pick)}
    order = rng.permutation(pick)
    return [dict(possession_id=int(p), split=split[int(p)], order=i) for i, p in enumerate(order)]


def clip_to_video(t: float, segments: list[list[float]]) -> float:
    """Clip time -> video time; segments: [clip_t0, video_t0, length] of each piece shown."""
    for c0, v0, n in segments:
        if t < c0 + n:
            return v0 + max(t - c0, 0.0)
    c0, v0, n = segments[-1]
    return v0 + min(t - c0, n)


def validate_tap_label(d: dict, duration_s: float) -> dict:
    taps = d.get("taps")
    if not isinstance(taps, list) or len(taps) > MAX_TAPS:
        raise LabelError("taps must be a list")
    clean = []
    for x in taps:
        if not isinstance(x, dict) or x.get("type") not in TYPES:
            raise LabelError(f"a tap needs a type out of {TYPES}")
        t = x.get("t")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 <= t <= duration_s + 1:
            raise LabelError("a tap must be a time inside the clip")
        clean.append({"type": x["type"], "t": round(float(t), 3)})
    nothing = d.get("nothing")
    if not isinstance(nothing, bool) or nothing == bool(clean):
        raise LabelError("either taps or 'nothing to mark', not both or neither")
    el = d.get("elapsed_s")
    if isinstance(el, bool) or not isinstance(el, (int, float)) or not 0 <= el <= MAX_ELAPSED_S:
        raise LabelError("elapsed_s must be seconds between 0 and 3600")
    return {"taps": sorted(clean, key=lambda x: x["t"]), "nothing": nothing, "elapsed_s": float(el)}


class TapApp(ReviewApp):
    """The page gets each clip's key and length only: not its split, not its possession,
    nothing from a detector."""

    mode, page, media = MODE, "tap.html", ("mp4", "video/mp4")

    def item_list(self) -> list[dict]:
        return [
            {"key": i["key"], "duration_s": i["duration_s"], "labeled": i["labeled"]}
            for i in super().item_list()
        ]

    def check(self, c: dict, labels: dict) -> tuple[dict, dict]:
        return validate_tap_label(labels, c["duration_s"]), {}


# --- pre-registered scoring ---------------------------------------------------------------


def merge_double(times, window_s: float) -> list[float]:
    """Times of one type -> the same with presses closer than `window_s` to the previous kept
    one dropped (a double press is one action)."""
    out: list[float] = []
    for t in sorted(times):
        if not out or t - out[-1] > window_s:
            out.append(float(t))
    return out


def match_times(ref, pred, window_s: float) -> int:
    """Number of one-to-one pairs at most `window_s` apart, closest pairs first."""
    pairs = sorted(
        (abs(r - p), i, j)
        for i, r in enumerate(ref)
        for j, p in enumerate(pred)
        if abs(r - p) <= window_s
    )
    used_r, used_p, n = set(), set(), 0
    for _, i, j in pairs:
        if i not in used_r and j not in used_p:
            used_r.add(i)
            used_p.add(j)
            n += 1
    return n


@dataclass
class Counts:
    tp: int = 0
    n_ref: int = 0
    n_pred: int = 0

    def add(self, other: Counts) -> None:
        self.tp += other.tp
        self.n_ref += other.n_ref
        self.n_pred += other.n_pred

    def scores(self) -> dict:
        p = self.tp / self.n_pred if self.n_pred else math.nan
        r = self.tp / self.n_ref if self.n_ref else math.nan
        f1 = 2 * p * r / (p + r) if p + r > 0 else math.nan
        return dict(
            tp=self.tp,
            taps=self.n_ref,
            detections=self.n_pred,
            precision=p,
            precision_ci=list(wilson(self.tp, self.n_pred)),
            recall=r,
            recall_ci=list(wilson(self.tp, self.n_ref)),
            f1=f1,
        )


def _counts(ref: list[float], pred: list[float], window_s: float) -> Counts:
    ref, pred = merge_double(ref, window_s), merge_double(pred, window_s)
    return Counts(match_times(ref, pred, window_s), len(ref), len(pred))


def score_taps(possessions: list[dict], window_s: float = 1.0) -> dict:
    """possessions: [{taps: [{type, t}], detections: [{type, t}]}], times in video seconds,
    detections already restricted to the same clip window. -> scores per type, "screen"
    (pick-and-roll and off-ball screen as one type), and "all" (types pooled)."""
    per = {k: Counts() for k in (*TYPES, "screen", "all")}
    for p in possessions:
        for typ in TYPES:
            c = _counts(
                [x["t"] for x in p["taps"] if x["type"] == typ],
                [x["t"] for x in p["detections"] if x["type"] == typ],
                window_s,
            )
            per[typ].add(c)
            per["all"].add(c)
        screens = ("pick_and_roll", "off_ball_screen")
        per["screen"].add(
            _counts(
                [x["t"] for x in p["taps"] if x["type"] in screens],
                [x["t"] for x in p["detections"] if x["type"] in screens],
                window_s,
            )
        )
    return {k: v.scores() for k, v in per.items()} | {"possessions": len(possessions)}


def split_rows(clips: list[dict], taps: dict, pred, split: str) -> tuple[list[dict], list[bool]]:
    """Scoring input for one split: per drawn possession, the taps in video time and the
    detections (pred: possession_id, type, t in video time; and game_id when the clips come
    from several games) inside the clip's live stretches.
    -> (rows for score_taps, usable flag per row). Raises LabelError if a clip isn't tapped."""
    rows, usable, missing = [], [], []
    for c in clips:
        if c["split"] != split:
            continue
        if c["key"] not in taps:
            missing.append(c["key"])
            continue
        seg = c["segments"]
        tap = [
            {"type": x["type"], "t": clip_to_video(x["t"], seg)}
            for x in taps[c["key"]]["labels"]["taps"]
        ]
        d = pred[pred["possession_id"] == c["possession_id"]]
        if "game_id" in c:
            if "game_id" not in pred:
                raise LabelError("clips come from several games: pred needs a game_id column")
            d = d[d["game_id"] == c["game_id"]]
        inside = np.zeros(len(d), bool)
        for _, v0, n in seg:
            inside |= ((d["t"] >= v0) & (d["t"] <= v0 + n)).to_numpy()
        rows.append({"taps": tap, "detections": d[inside][["type", "t"]].to_dict("records")})
        usable.append(bool(c["usable"]))
    if missing:
        raise LabelError(f"not tapped yet: {missing}")
    return rows, usable
