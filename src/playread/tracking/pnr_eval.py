"""Video PnRs vs hand-marked ground truth.

Ground truth: one line per real PnR, the game clock when the screen is set, e.g.
    3P 6:40
    3P 0:45.2  slip
("#" starts a comment; anything after the clock is a free-text note). A whole-second clock
"6:40" is shown while 399 s < clock <= 400 s, so it maps to the middle, 399.5 s. Game clock
-> video time goes through the clock-running runs of the scoreboard OCR.

Funnel: for each hand-marked PnR, the first step of the strict pipeline where it is lost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from playread.plays.defense import guard_of, match_defenders
from playread.plays.screens import ScreenConfig
from playread.plays.view import HZ, ball_holder, build_view

FUNNEL_STEPS = (
    "not_processed",  # no processed frame there, or a replay segment
    "mapping_or_truncation",  # camera calibration lost / too few players with a position
    "bh_unknown",  # no ball holder around the screen
    "no_window",  # possession filter (teams, half court) dropped it
    "screener_not_tracked",  # no teammate within reach of the ball handler
    "defender_matching",  # the matched defender is never in contact with the screener
    "thresholds",  # the full strict rule doesn't fire
    "ids",  # detected, but a role's id isn't stable over the 5 s window
    "detected",  # detected with all four ids stable
)

_MMSS = re.compile(r"^(\d)\s*P\s+(\d{1,2}):(\d{2})(?:\.(\d))?\s*(.*)$", re.I)  # 3P 6:40
_SS_T = re.compile(r"^(\d)\s*P\s+(\d{1,2})\.(\d)\s*(.*)$", re.I)  # 3P 45.2 (last minute)


@dataclass(frozen=True)
class EvalConfig:
    match_tol_s: float = 2.0
    clip_before_s: float = 3.0
    clip_after_s: float = 3.0
    clip_fps: int = 10


def parse_gt(text: str) -> pd.DataFrame:
    """-> period, clock (seconds left), note, line. Raises on lines it can't read."""
    rows = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if m := _MMSS.match(line):
            per, mm, ss, tenth, note = m.groups()
            if int(ss) > 59:
                raise ValueError(f"line {n}: seconds > 59 in {raw!r}")
            clock = int(mm) * 60 + int(ss) + (int(tenth) / 10 if tenth else -0.5)
        elif m := _SS_T.match(line):
            per, ss, tenth, note = m.groups()
            clock = int(ss) + int(tenth) / 10
        else:
            raise ValueError(f"line {n}: can't read {raw!r} (expected e.g. '3P 6:40')")
        rows.append(dict(period=int(per), clock=float(clock), note=note.strip(), line=n))
    return pd.DataFrame(rows, columns=["period", "clock", "note", "line"])


def gt_to_video(gt: pd.DataFrame, runs: pd.DataFrame, tol: float = 1.0) -> pd.DataFrame:
    """Adds video time `t` (NaN when no clock-running run covers that clock)."""
    t = []
    for r in gt.itertuples():
        m = runs[
            (runs["period"] == r.period)
            & (runs["clock1"] - tol <= r.clock)
            & (r.clock <= runs["clock0"] + tol)
        ]
        if m.empty:
            t.append(np.nan)
            continue
        x = m.iloc[0]
        t.append(float(np.clip(x["t0"] + (x["clock0"] - r.clock), x["t0"], x["t1"])))
    return gt.assign(t=t)


def match_events(gt_t: np.ndarray, pred_t: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one matching by time (closest pairs first). -> (gt -> pred index or -1,
    pred -> gt index or -1)."""
    gt_t, pred_t = np.asarray(gt_t, float), np.asarray(pred_t, float)
    g2p, p2g = np.full(len(gt_t), -1), np.full(len(pred_t), -1)
    if not len(gt_t) or not len(pred_t):
        return g2p, p2g
    d = np.abs(gt_t[:, None] - pred_t[None, :])
    for flat in np.argsort(d, axis=None):
        i, j = np.unravel_index(flat, d.shape)
        if d[i, j] > tol:
            break
        if g2p[i] < 0 and p2g[j] < 0:
            g2p[i], p2g[j] = j, i
    return g2p, p2g


def precision_recall(gt_t, pred_t, tol: float) -> dict:
    g2p, p2g = match_events(gt_t, pred_t, tol)
    n_gt, n_pred = len(g2p), len(p2g)
    hit = int((g2p >= 0).sum())
    return dict(
        gt=n_gt,
        predicted=n_pred,
        matched=hit,
        recall=hit / n_gt if n_gt else None,
        precision=int((p2g >= 0).sum()) / n_pred if n_pred else None,
    )


def funnel(
    gt: pd.DataFrame,
    *,
    frames: pd.DataFrame,
    segs: pd.DataFrame,
    tf25: pd.DataFrame,
    ball25: pd.DataFrame,
    wins: pd.DataFrame,
    pnrs: pd.DataFrame,
    spec,
    scfg: ScreenConfig,
    tol: float,
    min_players: int = 6,
) -> pd.DataFrame:
    """gt (with video time t) + `lost_at`: the first FUNNEL_STEPS step that fails.
    frames: processed video frames (t, how); segs: camera segments (t0, t1, replay);
    tf25: players at 25 Hz; ball25: ball rows with `holder`; wins: strict windows;
    pnrs: strict on-ball screens with `stable` (role_stability)."""
    players = tf25[tf25["entity_id"] != "ball"]
    full = pd.concat([players, ball25.drop(columns="holder", errors="ignore")])
    ft = frames["t"].to_numpy(float)
    lost = (frames["how"] == "lost").to_numpy()
    out = []
    for r in gt.itertuples():
        out.append(
            _first_loss(
                r.t,
                ft,
                lost,
                segs,
                players,
                full,
                ball25,
                wins,
                pnrs,
                spec,
                scfg,
                tol,
                min_players,
            )
        )
    return gt.assign(lost_at=out)


def _first_loss(t, ft, lost, segs, players, full, ball25, wins, pnrs, spec, scfg, tol, min_p):
    if not np.isfinite(t):
        return "not_processed"
    near = np.abs(ft - t) <= 0.5
    seg = segs[(segs["t0"] <= t) & (segs["t1"] >= t)]
    if not near.any() or seg.empty or bool(seg["replay"].iloc[0]):
        return "not_processed"
    w1 = np.abs(ft - t) <= 1.0
    f = int(round(t * HZ))
    pw = players[players["frame"].between(f - HZ, f + HZ)]
    per_frame = pw.groupby("frame").size()
    n_players = per_frame.reindex(range(f - int(HZ), f + int(HZ) + 1), fill_value=0)
    if lost[w1].mean() > 0.5 or n_players.median() < min_p:
        return "mapping_or_truncation"
    bw = ball25[ball25["frame"].between(f - int(1.5 * HZ), f + int(0.5 * HZ))]
    if len(bw) < 0.2 * 2.0 * HZ:
        return "bh_unknown"
    w = wins[(wins["start_frame"] <= f) & (wins["end_frame"] >= f)]
    if w.empty:
        return "no_window"
    w = w.iloc[0]
    view = build_view(
        full,
        offense_team=w["offense_team"],
        defense_team=w["defense_team"],
        start_frame=int(w["start_frame"]),
        end_frame=int(w["end_frame"]),
        attack_side=int(w["attack_side"]),
        spec=spec,
    )
    if len(view.off_ids) < 2 or not len(view.def_ids):
        return "screener_not_tracked"
    i = view.index_of(f)
    lo, hi = max(i - int(1.5 * HZ), 0), min(i + int(1.5 * HZ), len(view.frames) - 1)
    h_team, h_idx = ball_holder(view, 1.0, 10.0)
    guards = guard_of(match_defenders(view, scfg.defender_matching), view.off.shape[1])
    lag = int(round(scfg.defender_matching.pre_screen_lag_s * HZ))
    any_s, any_contact = False, False
    for k in range(lo, hi + 1):
        if h_team[k] != "off":
            continue
        e = h_idx[k]
        for s in range(view.off.shape[1]):
            if s == e:
                continue
            d_se = np.hypot(*(view.off[k, s] - view.off[k, e]))
            if not d_se <= scfg.screenee.max_dist_to_screener + 0.5:
                continue
            any_s = True
            ed = guards[max(k - lag, 0), e]
            if ed >= 0:
                d = np.hypot(*(view.off[k, s] - view.deff[k, ed]))
                any_contact |= bool(d <= scfg.screener.max_dist_to_screenee_defender)
    if not any_s:
        return "screener_not_tracked"
    if not any_contact:
        return "defender_matching"
    hit = pnrs[(pnrs["t"] - t).abs() <= tol] if len(pnrs) else pnrs
    if hit.empty:
        return "thresholds"
    if not bool(hit["stable"].any()):
        return "ids"
    return "detected"
