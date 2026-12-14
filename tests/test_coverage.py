"""Coverage classifier on synthetic PnRs: screen at P=(4.8, 0) at t0=1.5 s, rim at x=12.73.
BH dribbles down x=4 (y +3 -> -3 over 3 s) then turns toward the baseline."""

import numpy as np
import pandas as pd
import pytest

from playread.court import NBA
from playread.plays.coverage import (
    CoverageConfig,
    DropConfig,
    classify_coverage,
    classify_pnrs,
    coverage_features,
)
from tests.synthetic import make_tracking, still
from tests.test_plays import view_of

T0 = 37  # frame at t = 1.48 s


def path(*keys):
    """Piecewise-linear path through (t, (x, y)) keyframes, held at both ends."""
    ts = np.array([k[0] for k in keys])
    xs = np.array([k[1][0] for k in keys])
    ys = np.array([k[1][1] for k in keys])
    return lambda t: (float(np.interp(t, ts, xs)), float(np.interp(t, ts, ys)))


def rel(base, dx, dy):
    return lambda t: (base(t)[0] + dx, base(t)[1] + dy)


BH = path((0.0, (4.0, 3.0)), (3.0, (4.0, -3.0)), (4.0, (6.0, -5.0)))
TRAIL = rel(BH, 0.8, 0.0)  # BHD on the rim side of BH


SCREENER = still(4.8, 0.0)
DEFAULT = CoverageConfig()


def scene(sd, bhd=TRAIL, screener=SCREENER):
    offense = {
        "o0": BH,
        "o1": screener,
        "o2": still(11.5, 6.5),
        "o3": still(11.5, -6.5),
        "o4": still(2.0, 6.0),
    }
    defense = {
        "d0": bhd,
        "d1": sd,
        "d2": still(10.8, 5.5),
        "d3": still(10.8, -5.5),
        "d4": still(4.0, 5.5),
    }
    return make_tracking(offense, defense, lambda t: (*BH(t), 1.0), 4.0)


PNR = {
    "possession_id": 0,
    "frame": T0,
    "screenee_id": "o0",
    "screener_id": "o1",
    "screenee_def_id": "d0",
    "screener_def_id": "d1",
    "x": 4.8,
    "y": 0.0,
}


def coverage_of(trk, pnr=PNR, cfg=DEFAULT):
    f = coverage_features(view_of(trk), pd.Series(pnr), cfg)
    return classify_coverage(f, cfg), f


def test_drop():
    sd = path((1.5, (5.8, 0.0)), (2.0, (8.5, 0.0)))  # sags to 3.7 m below P
    cov, f = coverage_of(scene(sd))
    assert cov == "drop", f
    assert f["sd_median_depth"] > 2.5


def test_hedge():
    sd = path((1.5, (5.8, 0.0)), (1.75, (4.2, -1.0)), (2.1, (5.6, 0.3)))  # up to BH and back
    bhd = path((0.0, (4.8, 3.0)), (1.2, (3.6, 2.2)), (2.3, (3.6, 2.2)), (3.0, (4.8, -2.6)))
    cov, f = coverage_of(scene(sd, bhd=bhd))
    assert cov == "hedge", f
    assert f["sd_hedge_contact"] and f["sd_recovered"]


def test_switch():
    sd = path((1.5, (5.8, 0.0)), (2.3, (4.8, -1.6)), (3.0, (4.8, -3.0)), (4.0, (6.8, -5.0)))
    bhd = path((0.0, (4.8, 3.0)), (1.3, (4.8, 0.4)), (1.9, (5.6, 0.6)))  # stays on S
    cov, f = coverage_of(scene(sd, bhd=bhd))
    assert cov == "switch", f


def test_blitz():
    sd = path((1.5, (5.8, 0.0)), (1.8, (4.7, -1.3)), (3.0, (4.7, -3.7)))  # both on BH
    cov, f = coverage_of(scene(sd))
    assert cov == "blitz", f
    assert f["blitz_s"] >= 0.5


def test_sd_wandering_off_is_other():
    sd = path((1.5, (5.8, 0.0)), (2.0, (9.0, 6.0)))  # leaves the P-R line, not at BH
    assert coverage_of(scene(sd))[0] == "other"


def test_missing_screener_defender_is_unclear():
    assert coverage_of(scene(still(8.5, 0.0)), {**PNR, "screener_def_id": None})[0] == "unclear"


def test_thresholds_come_from_config():
    sd = path((1.5, (5.8, 0.0)), (2.0, (8.5, 0.0)))
    deep = CoverageConfig(drop=DropConfig(min_depth_below_screen=5.0))
    assert coverage_of(scene(sd), cfg=deep)[0] == "other"


def test_classify_pnrs_table():
    trk = scene(path((1.5, (5.8, 0.0)), (2.0, (8.5, 0.0))))
    poss = pd.DataFrame(
        {
            "possession_id": [0],
            "offense_team_id": ["O"],
            "defense_team_id": ["D"],
            "attack_side": [1],
        }
    )
    out = classify_pnrs(trk, poss, pd.DataFrame([PNR]), NBA, CoverageConfig())
    assert out.loc[0, "coverage"] == "drop"
    assert out.loc[0, "sd_median_depth"] == pytest.approx(3.7, abs=0.4)


def _drop_trk_with_gap(frac):
    """Drop scene with SD's rows removed for `frac` of the 2 s judging window."""
    sd = path((1.5, (5.8, 0.0)), (2.0, (8.5, 0.0)))
    trk = scene(sd)
    n = int(round(frac * 2.0 * 25))
    gone = (trk["entity_id"] == "d1") & trk["frame"].between(T0 + 5, T0 + 4 + n)
    return trk[~gone]


def test_partial_info_short_gap_still_classified():
    cov, f = coverage_of(_drop_trk_with_gap(0.2))
    assert cov == "drop", f


def test_partial_info_long_gap_is_unclear():
    cov, f = coverage_of(_drop_trk_with_gap(0.5))
    assert cov == "unclear" and f["max_missing"] > 0.3
