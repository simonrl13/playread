"""Ball holder from image-space detections: who has the ball matters, not where it flies.

Per frame: if the ball box sits on a player's box (hands / dribble region), that player holds
it. A ball seen away from every player is in the air (position unknown: we can't project a
ball without its height). Missing detections are bridged: same holder on both sides of a
short gap -> that holder; otherwise the last holder is kept briefly. Short flickers to
another holder are removed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HELD, AIR, UNKNOWN = "held", "air", "unknown"


@dataclass(frozen=True)
class BallHolderConfig:
    pad_x: float = 0.25  # widen the player box by this fraction of its width on each side
    top: float = -0.05  # ball center may be this fraction of box height above the box top
    bottom: float = 1.02  # ... and down to this fraction (dribble at the feet)
    min_ball_conf: float = 0.15
    max_gap_s: float = 1.0  # bridge same-holder gaps up to this long
    hold_s: float = 0.4  # keep the last holder this long when the next one is unknown
    min_run_s: float = 0.2  # holder runs shorter than this between two others are noise


def holder_candidates(ball_xyxy: np.ndarray, players_xyxy: np.ndarray, cfg: BallHolderConfig):
    """Index of the player whose (padded) box contains the ball center, nearest to the box's
    hand height; -1 if none."""
    if len(players_xyxy) == 0:
        return -1
    bx, by = (ball_xyxy[0] + ball_xyxy[2]) / 2, (ball_xyxy[1] + ball_xyxy[3]) / 2
    x0, y0, x1, y1 = players_xyxy.T
    w, h = x1 - x0, y1 - y0
    inside = (
        (bx >= x0 - cfg.pad_x * w)
        & (bx <= x1 + cfg.pad_x * w)
        & (by >= y0 + cfg.top * h)
        & (by <= y0 + cfg.bottom * h)
    )
    if not inside.any():
        return -1
    hand = np.c_[(x0 + x1) / 2, y0 + 0.5 * h]
    d = np.hypot(hand[:, 0] - bx, hand[:, 1] - by) / np.maximum(h, 1)
    d[~inside] = np.inf
    return int(np.argmin(d))


def raw_holders(
    frames: pd.DataFrame, balls: pd.DataFrame, players: pd.DataFrame, cfg: BallHolderConfig
) -> pd.DataFrame:
    """frames: frame, t. balls: frame, conf, x0..y1. players: frame, entity_id, x0..y1.
    -> frame, t, state, holder (entity id or None), from detections only."""
    b = (
        balls[balls["conf"] >= cfg.min_ball_conf]
        .sort_values("conf")
        .drop_duplicates("frame", keep="last")
        .set_index("frame")
    )
    p_by = {f: g for f, g in players.groupby("frame")}
    state, holder = [], []
    for f in frames["frame"]:
        if f not in b.index:
            state.append(UNKNOWN)
            holder.append(None)
            continue
        ps = p_by.get(f)
        box = b.loc[f, ["x0", "y0", "x1", "y1"]].to_numpy(float)
        k = (
            -1
            if ps is None
            else holder_candidates(box, ps[["x0", "y0", "x1", "y1"]].to_numpy(float), cfg)
        )
        if k < 0:
            state.append(AIR)
            holder.append(None)
        else:
            state.append(HELD)
            holder.append(ps["entity_id"].iloc[k])
    return frames[["frame", "t"]].assign(state=state, holder=holder).reset_index(drop=True)


def smooth_holders(raw: pd.DataFrame, cfg: BallHolderConfig) -> pd.DataFrame:
    """Bridge gaps and remove flickers. Adds `filled` (holder came from smoothing)."""
    t = raw["t"].to_numpy(float)
    h = np.array([None if pd.isna(x) else x for x in raw["holder"]], dtype=object)
    st = raw["state"].to_numpy(object).copy()
    filled = np.zeros(len(h), bool)
    known = [i for i in range(len(h)) if h[i] is not None]
    # 1) drop short runs of a holder sandwiched between two runs of another (same) holder
    runs = []
    for i in known:
        if runs and runs[-1][2] == h[i]:
            runs[-1][1] = i
        else:
            runs.append([i, i, h[i]])
    for k in range(1, len(runs) - 1):
        a, b, who = runs[k]
        if t[b] - t[a] < cfg.min_run_s and runs[k - 1][2] == runs[k + 1][2] != who:
            for i in range(a, b + 1):
                if h[i] == who:
                    h[i] = runs[k - 1][2]
                    filled[i] = True
    # 2) bridge gaps between detections
    known = [i for i in range(len(h)) if h[i] is not None]
    for a, b in zip(known[:-1], known[1:], strict=True):
        if b - a < 2:
            continue
        gap = t[b] - t[a]
        seen_air = any(st[i] == AIR for i in range(a + 1, b))  # a pass/shot in between
        for i in range(a + 1, b):
            if st[i] == AIR:
                break
            if h[a] == h[b] and gap <= cfg.max_gap_s and not seen_air:
                h[i], st[i], filled[i] = h[a], HELD, True
            elif t[i] - t[a] <= cfg.hold_s:
                h[i], st[i], filled[i] = h[a], HELD, True
    return raw.assign(holder=h, state=st, filled=filled)
