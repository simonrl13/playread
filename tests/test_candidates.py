"""Recall-first PnR candidates on the synthetic drop scene of test_coverage (screen at
P=(4.8, 0), BH dribbling past at t ~ 1.5 s)."""

import numpy as np

from playread.plays.candidates import CandidateConfig, screen_candidates
from tests.test_coverage import T0, path, scene
from tests.test_plays import view_of

SD = path((1.5, (5.8, 0.0)), (2.0, (8.5, 0.0)))


CFG = CandidateConfig()


def _cands(trk, cfg=CFG):
    return screen_candidates(view_of(trk), cfg)


def test_candidate_found_at_the_screen():
    c = _cands(scene(SD))
    hit = c[(c["screenee_id"] == "o0") & (c["screener_id"] == "o1")]
    assert len(hit) == 1
    assert abs(int(hit["frame"].iloc[0]) - T0) <= 10
    assert hit["screener_def_id"].iloc[0] is not None


def test_candidate_survives_missing_screener_defender():
    trk = scene(SD)
    trk = trk[trk["entity_id"] != "d1"]  # SD never tracked
    c = _cands(trk)
    hit = c[(c["screenee_id"] == "o0") & (c["screener_id"] == "o1")]
    assert len(hit) == 1  # BH + S + some defender (BHD) is enough


def test_no_candidate_without_a_ball_holder():
    trk = scene(SD)
    ball = trk["entity_id"] == "ball"
    trk.loc[ball, ["x", "y"]] = [-13.0, 7.0]  # ball far from everyone: nobody holds it
    assert _cands(trk).empty


def test_holder_gap_is_filled():
    trk = scene(SD)
    gap = (trk["entity_id"] == "ball") & trk["frame"].between(T0 - 5, T0 + 5)
    trk = trk[~gap]  # ball lost around the screen (occlusion)
    c = _cands(trk)
    assert ((c["screenee_id"] == "o0") & (c["screener_id"] == "o1")).sum() == 1
    assert np.isfinite(c["min_sep"]).all()
