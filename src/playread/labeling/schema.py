"""Label vocabularies and validation for the hand-labelling tool.

Two modes:
  possessions — the possession type, when the defense becomes set, and every ball screen
                (frame of the screen), over the whole possession. Measures the possession
                classifier, the defense-set detector and ball-screen recall/precision.
  pnr         — one detected PnR: is it a real PnR, how was it defended, what came of it.
                Measures PnR precision; coverage labels train/evaluate the coverage classifier.
  video_pnr   — confirm mode on video: one candidate clip, real PnR yes / no / unclear,
                optional coverage, and the seconds spent deciding (confirmation cost).
  clip_review — one possession on video with the player rings and the ball holder drawn in:
                when a ring jumps to another player, whether the attacking team and the start
                and end are right, and whether the ball holder is right at a few moments.
  ball_check  — one circled spot in a picture: is it the ball, yes / no / can't tell.
"""

from __future__ import annotations

POSSESSION_TYPES = ("transition", "early_offense", "halfcourt", "backcourt", "unclear")
IS_PNR = ("yes", "no", "unclear")
COVERAGES = ("drop", "hedge", "switch", "blitz", "ice", "other", "unclear")
OUTCOMES = (
    "bh_shot",  # ball handler shoots
    "pass_shot",  # pass -> shot by a teammate (zone required)
    "roll_pop_finish",  # screener rolls / pops and finishes
    "switch_mismatch",  # defense switches, offense attacks the mismatch
    "turnover",
    "reset",  # reset / no action
    "unclear",
)
SHOT_OUTCOMES = frozenset({"bh_shot", "pass_shot", "roll_pop_finish"})
SHOT_ZONES = ("rim", "paint", "midrange", "corner3", "above_break3")
MODES = ("possessions", "pnr", "video_pnr", "clip_review", "ball_check", "action_tap")
MAX_NOTES = 500


class LabelError(ValueError):
    pass


def _choice(d: dict, key: str, options: tuple[str, ...], required: bool = False):
    v = d.get(key)
    if v is None or v == "":
        if required:
            raise LabelError(f"{key} is required")
        return None
    if v not in options:
        raise LabelError(f"{key} must be one of {options}, got {v!r}")
    return v


def _frame(v, lo: int, hi: int, key: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise LabelError(f"{key} must be an integer frame")
    if not lo <= v <= hi:
        raise LabelError(f"{key} frame {v} outside the clip [{lo}, {hi}]")
    return v


def _notes(d: dict) -> str:
    n = d.get("notes") or ""
    if not isinstance(n, str) or len(n) > MAX_NOTES:
        raise LabelError(f"notes must be text of at most {MAX_NOTES} characters")
    return n


def validate_possession_label(d: dict, frame_range: tuple[int, int]) -> dict:
    lo, hi = frame_range
    screens = d.get("ball_screens") or []
    if not isinstance(screens, list) or len(screens) > 30:
        raise LabelError("ball_screens must be a list of frames")
    ds = d.get("defense_set_frame")
    return {
        "possession_type": _choice(d, "possession_type", POSSESSION_TYPES, required=True),
        "defense_set_frame": None if ds is None else _frame(ds, lo, hi, "defense_set_frame"),
        "defense_never_set": bool(d.get("defense_never_set", False)),
        "ball_screens": sorted(_frame(f, lo, hi, "ball_screens") for f in screens),
        "notes": _notes(d),
    }


def validate_pnr_label(d: dict) -> dict:
    is_pnr = _choice(d, "is_pnr", IS_PNR, required=True)
    coverage = _choice(d, "coverage", COVERAGES)
    outcome = _choice(d, "outcome", OUTCOMES)
    zone = _choice(d, "shot_zone", SHOT_ZONES)
    if is_pnr != "yes" and (coverage or outcome):
        raise LabelError("coverage / outcome only for real PnRs (is_pnr = yes)")
    if outcome in SHOT_OUTCOMES and zone is None:
        raise LabelError(f"shot_zone is required for outcome {outcome}")
    if outcome not in SHOT_OUTCOMES and zone is not None:
        raise LabelError("shot_zone only for shot outcomes")
    return {
        "is_pnr": is_pnr,
        "coverage": coverage,
        "outcome": outcome,
        "shot_zone": zone,
        "notes": _notes(d),
    }


MAX_ELAPSED_S = 3600.0


def validate_confirm_label(d: dict) -> dict:
    is_pnr = _choice(d, "is_pnr", IS_PNR, required=True)
    coverage = _choice(d, "coverage", COVERAGES)
    if is_pnr != "yes" and coverage:
        raise LabelError("coverage only for real PnRs (is_pnr = yes)")
    el = d.get("elapsed_s")
    if isinstance(el, bool) or not isinstance(el, (int, float)) or not 0 <= el <= MAX_ELAPSED_S:
        raise LabelError("elapsed_s must be seconds between 0 and 3600")
    return {"is_pnr": is_pnr, "coverage": coverage, "elapsed_s": float(el), "notes": _notes(d)}


YES_NO = ("yes", "no", "unclear")
BOUNDS = ("ok", "start_wrong", "end_wrong", "both_wrong", "unclear")
MAX_JUMPS = 100


def validate_review_label(d: dict, duration_s: float, n_moments: int) -> dict:
    jumps = d.get("jumps")
    if not isinstance(jumps, list) or len(jumps) > MAX_JUMPS:
        raise LabelError("jumps must be a list of times")
    for j in jumps:
        if isinstance(j, bool) or not isinstance(j, (int, float)) or not 0 <= j <= duration_s + 1:
            raise LabelError("a jump must be a time inside the clip")
    ball = d.get("ball")
    if not isinstance(ball, list) or len(ball) != n_moments or any(b not in YES_NO for b in ball):
        raise LabelError(f"ball must be {n_moments} answers out of {YES_NO}")
    el = d.get("elapsed_s")
    if isinstance(el, bool) or not isinstance(el, (int, float)) or not 0 <= el <= MAX_ELAPSED_S:
        raise LabelError("elapsed_s must be seconds between 0 and 3600")
    return {
        "jumps": sorted(float(j) for j in jumps),
        "team": _choice(d, "team", YES_NO, required=True),
        "bounds": _choice(d, "bounds", BOUNDS, required=True),
        "ball": list(ball),
        "elapsed_s": float(el),
    }


def validate_ball_label(d: dict) -> dict:
    el = d.get("elapsed_s")
    if isinstance(el, bool) or not isinstance(el, (int, float)) or not 0 <= el <= MAX_ELAPSED_S:
        raise LabelError("elapsed_s must be seconds between 0 and 3600")
    return {"ball": _choice(d, "ball", YES_NO, required=True), "elapsed_s": float(el)}
