import numpy as np
import pandas as pd
import pytest

from tests import CV_SKIP

pytest.importorskip("cv2", reason=CV_SKIP)

from playread.court.spec import FIBA  # noqa: E402
from playread.tracking.jitter import GateConfig, compare, steps  # noqa: E402


def run(noise=0.0, lost=(), n=40, seed=0):
    rng = np.random.default_rng(seed)
    frames = pd.DataFrame({"frame": np.arange(n) * 3, "t": np.arange(n) / 10, "cut": 0.0})
    frames.loc[20, "cut"] = 1.0
    frames["H"] = [None if k in lost else [1.0] * 9 for k in range(n)]
    x = np.arange(n) * 0.3 + rng.normal(0, noise, n)
    x[20:] -= 12.0  # another view after the cut: not a jump
    x[list(lost)] = np.nan
    dets = pd.DataFrame({"frame": frames["frame"], "cls": "player", "x": x, "y": 0.0})
    return frames, dets.assign(trk_botsort=1)


def test_smooth_movement_has_no_wobble_and_cuts_are_not_jumps():
    s = steps(run()[1], run()[0], 0.5, GateConfig())
    assert len(s) == 2 * 18
    assert s["wobble"].max() == pytest.approx(0, abs=1e-9)
    assert s["speed"].max() == pytest.approx(3.0)


def test_gate_compares_the_same_person_steps():
    cfg = GateConfig()
    r = compare(run(0.2), run(0.02, lost=[5]), FIBA, 0.5, cfg)
    assert r["person_steps"] == 36 - 3
    assert r["new"]["court_share"] == pytest.approx(39 / 40)
    assert r["pass"]
    assert not compare(run(0.02), run(0.2), FIBA, 0.5, cfg)["pass_no_jumpier"]
    few = compare(run(0.2), run(0.02, lost=[2, 7, 12]), FIBA, 0.5, cfg)
    assert few["pass_no_jumpier"] and not few["pass"]
