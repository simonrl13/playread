"""Who has the ball, decided over time from weak ball detections.

The ball is hidden behind bodies in a large share of broadcast frames, so single frames can't
answer. Here one live stretch of a possession is a hidden Markov model: the state is the
attacker holding the ball, somebody else (a defender, a referee, an attacker who isn't
tracked), or "loose" (pass, shot, rebound). Ball candidates of every
confidence vote for the player whose box they lie in; possession changes hands rarely.
Forward-backward gives the probability of each state per moment; the holder is only "known"
where one state is clearly more probable than all others.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LOOSE = "loose"


@dataclass(frozen=True)
class BallPathConfig:
    conf_gain: float = 6.0  # evidence of a candidate = conf_gain * confidence (log odds)
    correlated: float = 0.5  # neighbouring frames repeat each other's evidence
    loose_in_box: float = 1.5  # log penalty: a loose ball that happens to lie in a box
    other_in_box: float = 1.5  # log penalty: in an attacker's box, but somebody else has it
    pad_x: float = 0.25  # player box widened by this share of its width on each side
    top: float = -0.15  # ball from this far above the box (share of its height) ...
    bottom: float = 1.02  # ... to this far down
    release_per_s: float = 0.35  # a holder lets go of the ball this often
    loose_s: float = 0.7  # typical time of a pass
    handover_per_s: float = 0.03  # direct change of hands, no loose ball seen
    known_p: float = 0.8  # probability needed to call the holder known


def _inside(boxes: np.ndarray, balls: np.ndarray, cfg: BallPathConfig) -> np.ndarray:
    """(balls, boxes) True where the ball's center lies in the widened player box."""
    bx, by = (balls[:, 1] + balls[:, 3]) / 2, (balls[:, 2] + balls[:, 4]) / 2
    x0, y0, x1, y1 = boxes.T
    w, h = x1 - x0, y1 - y0
    with np.errstate(invalid="ignore"):
        return (
            (bx[:, None] >= x0 - cfg.pad_x * w)
            & (bx[:, None] <= x1 + cfg.pad_x * w)
            & (by[:, None] >= y0 + cfg.top * h)
            & (by[:, None] <= y0 + cfg.bottom * h)
        )


def evidence(
    boxes: np.ndarray, balls: np.ndarray, others: np.ndarray, cfg: BallPathConfig
) -> np.ndarray:
    """Log likelihood of one moment for each player, then "somebody else", then "loose".
    boxes: (n, 4), NaN where the player isn't visible; balls: (m, 5) conf, x0, y0, x1, y1;
    others: (k, 4) boxes of all other people in the picture."""
    n = len(boxes)
    out = np.zeros(n + 2)
    if not len(balls):
        return out
    gain = cfg.correlated * cfg.conf_gain * balls[:, 0]
    mine = _inside(boxes, balls, cfg)
    out[:n] = np.where(mine, gain[:, None], 0).max(axis=0, initial=0)
    theirs = _inside(others, balls, cfg).any(axis=1)
    out[n] = np.where(theirs, gain - cfg.other_in_box * mine.any(axis=1), 0).max(initial=0)
    free = ~mine.any(axis=1) & ~theirs
    out[n + 1] = max(
        np.where(free, gain, 0).max(), np.where(~free, gain - cfg.loose_in_box, 0).max(), 0.0
    )
    return out


def forward_backward(ev: np.ndarray, dt: float, cfg: BallPathConfig) -> np.ndarray:
    """ev: (T, n + 1) log likelihoods, last column "loose". -> (T, n + 1) probabilities."""
    n = ev.shape[1] - 1
    a = np.zeros((n + 1, n + 1))
    if n > 1:
        a[:n, :n] = cfg.handover_per_s * dt / (n - 1)
    a[:n, n] = cfg.release_per_s * dt
    a[n, :n] = dt / cfg.loose_s / max(n, 1)
    np.fill_diagonal(a, 0)
    np.fill_diagonal(a, 1 - a.sum(axis=1))
    like = np.exp(ev - ev.max(axis=1, keepdims=True))
    f, b = np.empty_like(ev), np.ones_like(ev)
    f[0] = like[0] / like[0].sum()
    for k in range(1, len(ev)):
        f[k] = (f[k - 1] @ a) * like[k]
        f[k] /= f[k].sum()
    for k in range(len(ev) - 2, -1, -1):
        b[k] = a @ (like[k + 1] * b[k + 1])
        b[k] /= b[k].sum()
    p = f * b
    return p / p.sum(axis=1, keepdims=True)


def holder_table(
    boxes: pd.DataFrame,
    balls: pd.DataFrame,
    frames: pd.DataFrame,
    cfg: BallPathConfig,
    others: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One live stretch, attackers only. boxes: frame, player, x0..y1; balls: frame, conf,
    x0..y1 on any video frames; others: frame, x0..y1 of everybody else on the tracked frames;
    frames: the tracked frames (frame, t). Each ball candidate counts for the nearest tracked
    frame. -> frame, t, state ('held' / 'other' / 'air' / 'unknown'), player, p."""
    fr = frames.sort_values("frame")
    f, t = fr["frame"].to_numpy(), fr["t"].to_numpy(float)
    players = sorted(boxes["player"].unique())
    if not len(f) or not players:
        return pd.DataFrame(columns=["frame", "t", "state", "player", "p"])
    grid = np.full((len(f), len(players), 4), np.nan)
    at = {v: k for k, v in enumerate(f)}
    col = {v: k for k, v in enumerate(players)}
    ok = boxes["frame"].isin(at)
    b = boxes[ok]
    grid[b["frame"].map(at), b["player"].map(col)] = b[["x0", "y0", "x1", "y1"]].to_numpy(float)
    step = int(np.median(np.diff(f))) if len(f) > 1 else 1
    bf = balls["frame"].to_numpy()
    sel = (bf >= f[0] - step) & (bf <= f[-1] + step)
    bv, bf = balls.loc[sel, ["conf", "x0", "y0", "x1", "y1"]].to_numpy(float), bf[sel]
    j = np.clip(np.searchsorted(f, bf), 1, max(len(f) - 1, 1))
    if len(f) > 1:
        j = np.where(np.abs(f[j - 1] - bf) <= np.abs(f[np.minimum(j, len(f) - 1)] - bf), j - 1, j)
    else:
        j = np.zeros(len(bf), int)
    rest = {}
    if others is not None:
        rest = {k: g[["x0", "y0", "x1", "y1"]].to_numpy(float) for k, g in others.groupby("frame")}
    none = np.empty((0, 4))
    ev = np.stack([evidence(grid[k], bv[j == k], rest.get(f[k], none), cfg) for k in range(len(f))])
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
    p = forward_backward(ev, dt, cfg)
    best = p.argmax(axis=1)
    top = p[np.arange(len(f)), best]
    known = top >= cfg.known_p
    n = len(players)
    state = np.select([~known, best == n + 1, best == n], ["unknown", "air", "other"], "held")
    who = [players[i] if s == "held" else None for i, s in zip(best, state, strict=True)]
    return pd.DataFrame({"frame": f, "t": t, "state": state, "player": who, "p": top})
