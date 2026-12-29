"""Milestone 3 building blocks on a PossessionView: the five tapped action types.

pick_and_roll / off_ball_screen come from `plays.screens.detect_screens` (ball screen or not);
handoff, cut and isolation are small rules here. Each action is reported at the moment
docs/TAPPING.md asks the tapper to mark:

- screen: the player using it passes the screener (closest approach, as detect_screens);
- handoff: the ball changes hands between two attackers standing close together;
- cut: the start of a fast run toward the rim by an attacker without the ball, not a run
  around a screen;
- isolation: the start of the holder's drive while every teammate stays spaced away and no
  screen is used.

Thresholds: configs/actions.yaml. Works on any producer (SportVU or CV) since it only reads
the view.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from playread.plays.screens import ScreenConfig, _runs, detect_screens
from playread.plays.view import HZ, PossessionView, ball_holder, speeds

TYPES = ("pick_and_roll", "off_ball_screen", "handoff", "cut", "isolation")
COLUMNS = ["type", "t", "frame", "player_id", "other_id"]


@dataclass(frozen=True)
class HolderConfig:
    max_dist: float = 1.0  # m, ball this close to an attacker = held
    max_z: float = 2.5


@dataclass(frozen=True)
class HandoffConfig:
    max_gap_s: float = 0.5  # ball unheld at most this long between giver and receiver
    max_dist: float = 1.5  # m, giver and receiver this close when the ball changes hands
    min_hold_s: float = 0.2  # each of them holds it at least this long (no flicker)


@dataclass(frozen=True)
class CutConfig:
    min_speed: float = 3.0  # m/s, smoothed
    min_s: float = 0.6  # run at least this long
    min_closer_m: float = 2.5  # rim distance drops at least this much over the run
    max_end_rim_m: float = 6.0  # run ends this close to the rim
    min_x: float = 0.0  # starts in the attacked half (normalized x)
    screen_s: float = 1.0  # a run whose player uses a screen within this is not a cut
    dedupe_s: float = 2.0  # same player within this -> one cut


@dataclass(frozen=True)
class IsolationConfig:
    min_hold_s: float = 1.5  # holder keeps the ball at least this long
    min_space_m: float = 4.0  # every teammate at least this far from the holder ...
    space_s: float = 1.0  # ... over this long from the start of the drive
    min_speed: float = 2.0  # m/s, the drive
    min_closer_m: float = 1.5  # rim distance drops this much within space_s
    screen_s: float = 2.0  # no screen for the holder within this
    max_rim_m: float = 99.0  # drive starts this close to the rim (not bringing the ball up)
    once_per_hold: bool = True


@dataclass(frozen=True)
class ActionConfig:
    smoothing_frames: int = 13  # speeds for cuts and drives
    holder: HolderConfig = field(default_factory=HolderConfig)
    screens: ScreenConfig = field(default_factory=ScreenConfig)
    handoff: HandoffConfig = field(default_factory=HandoffConfig)
    cut: CutConfig = field(default_factory=CutConfig)
    isolation: IsolationConfig = field(default_factory=IsolationConfig)
    shift_s: dict = field(default_factory=dict)  # per type, added to the reported time


def _row(kind, view, i, player, other=None) -> dict:
    return {
        "type": kind,
        "t": float(view.t[i]),
        "frame": int(view.frames[i]),
        "player_id": view.off_ids[player],
        "other_id": view.off_ids[other] if other is not None else None,
    }


def offense_holder(view: PossessionView, cfg: HolderConfig) -> np.ndarray:
    """Per frame: index of the attacker holding the ball, -1 otherwise."""
    team, idx = ball_holder(view, cfg.max_dist, cfg.max_z)
    return np.where(team == "off", idx, -1)


def _hold_runs(holder: np.ndarray) -> list[tuple[int, int, int]]:
    """(player, first, last) index runs of one attacker holding the ball."""
    out, F = [], len(holder)
    i = 0
    while i < F:
        if holder[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < F and holder[j + 1] == holder[i]:
            j += 1
        out.append((int(holder[i]), i, j))
        i = j + 1
    return out


def detect_handoffs(view: PossessionView, holder: np.ndarray, cfg: HandoffConfig) -> list[dict]:
    runs = [r for r in _hold_runs(holder) if (r[2] - r[1] + 1) / HZ >= cfg.min_hold_s]
    found = []
    for (a, _, a1), (b, b0, _) in zip(runs, runs[1:], strict=False):
        if a == b or (b0 - a1) / HZ > cfg.max_gap_s:
            continue
        d = np.hypot(*(view.off[b0, a] - view.off[b0, b]))
        if d <= cfg.max_dist:
            found.append(_row("handoff", view, b0, b, a))
    return found


def detect_cuts(
    view: PossessionView, holder: np.ndarray, sp: np.ndarray, users: dict, cfg: CutConfig
) -> list[dict]:
    """users: attacker index -> times (s) at which they used a screen."""
    rim_d = np.hypot(*(view.off - view.rim).transpose(2, 0, 1))
    found = []
    for j in range(view.off.shape[1]):
        with np.errstate(invalid="ignore"):
            fast = (sp[:, j] >= cfg.min_speed) & (holder != j)
        last = -np.inf
        for a, b in _runs(fast, 2, int(round(cfg.min_s * HZ))):
            if not np.isfinite(rim_d[a, j]) or not np.isfinite(rim_d[b, j]):
                continue
            if rim_d[a, j] - rim_d[b, j] < cfg.min_closer_m or rim_d[b, j] > cfg.max_end_rim_m:
                continue
            if view.off[a, j, 0] < cfg.min_x:
                continue
            ta, tb = view.t[a], view.t[b]
            if any(ta - cfg.screen_s <= u <= tb + cfg.screen_s for u in users.get(j, [])):
                continue
            if ta - last < cfg.dedupe_s:
                continue
            last = ta
            found.append(_row("cut", view, a, j))
    return found


def detect_isolations(
    view: PossessionView, holder: np.ndarray, sp: np.ndarray, users: dict, cfg: IsolationConfig
) -> list[dict]:
    rim_d = np.hypot(*(view.off - view.rim).transpose(2, 0, 1))
    w = max(1, int(round(cfg.space_s * HZ)))
    F, found = len(view.frames), []
    for h, i0, i1 in _hold_runs(holder):
        if (i1 - i0 + 1) / HZ < cfg.min_hold_s:
            continue
        for i in range(i0, i1 + 1):
            if not sp[i, h] >= cfg.min_speed or not rim_d[i, h] <= cfg.max_rim_m:
                continue
            k = min(i + w, F - 1)
            if not rim_d[i, h] - rim_d[k, h] >= cfg.min_closer_m:
                continue
            others = [m for m in range(view.off.shape[1]) if m != h]
            d = np.hypot(*(view.off[i : k + 1, others] - view.off[i : k + 1, h, None]).T)
            if not np.all(np.nan_to_num(d, nan=np.inf) >= cfg.min_space_m):
                continue
            if any(abs(u - view.t[i]) <= cfg.screen_s for u in users.get(h, [])):
                continue
            found.append(_row("isolation", view, i, h))
            if cfg.once_per_hold:
                break
    return found


def detect_actions(view: PossessionView, cfg: ActionConfig) -> pd.DataFrame:
    """All five action types in one possession: type, t (+ the type's shift), frame,
    player_id (screen user / receiver / cutter / holder), other_id (screener / giver)."""
    if len(view.frames) < 3 or view.off.shape[1] < 2:
        return pd.DataFrame(columns=COLUMNS)
    holder = offense_holder(view, cfg.holder)
    sp = speeds(view.off, view.t, cfg.smoothing_frames)
    rows = []
    users: dict[int, list[float]] = {}
    if view.deff.shape[1]:
        scr = detect_screens(
            view, cfg.screens, holder_max_dist=cfg.holder.max_dist, holder_max_z=cfg.holder.max_z
        )
        for r in scr.itertuples():
            e, s = view.off_ids.index(r.screenee_id), view.off_ids.index(r.screener_id)
            users.setdefault(e, []).append(float(r.t))
            kind = "pick_and_roll" if r.on_ball else "off_ball_screen"
            rows.append(_row(kind, view, view.index_of(r.frame), e, s))
    rows += detect_handoffs(view, holder, cfg.handoff)
    rows += detect_cuts(view, holder, sp, users, cfg.cut)
    rows += detect_isolations(view, holder, sp, users, cfg.isolation)
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    out = pd.DataFrame(rows, columns=COLUMNS)
    out["t"] = out["t"] + out["type"].map(lambda k: float(cfg.shift_s.get(k, 0.0)))
    return out.sort_values("t").reset_index(drop=True)
