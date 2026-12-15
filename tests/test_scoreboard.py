import numpy as np
import pandas as pd
import pytest

from tests import CV_SKIP

pytest.importorskip("cv2", reason=CV_SKIP)

from playread.cv.scoreboard import ClockConfig, game_time, parse_clock, running_segments  # noqa: E402


def test_parse_clock_formats():
    assert parse_clock(["3", None, None, "0", "7"]) == 187  # 3:07 (colon = two dots)
    assert parse_clock(["1", "0", None, None, "0", "0"]) == 600  # 10:00
    assert parse_clock(["2", "9", None, "9"]) == pytest.approx(29.9)  # last minute
    assert parse_clock(["7", None, "4"]) == pytest.approx(7.4)
    assert parse_clock(["3", None, None, "?", "7"]) is None
    assert parse_clock(["3", None, None, "6", "7"]) is None  # 67 s is not a clock
    assert parse_clock([]) is None


def test_running_segments_and_game_time():
    cfg = ClockConfig()
    t = np.arange(0, 40, 0.5)
    clock = np.where(t < 10, 300.0, 300.0 - (t - 10))  # stopped 10 s, then runs 30 s
    clock = np.floor(clock)  # the display shows whole seconds
    clock[40:44] = np.nan  # 2 s unreadable inside the run
    reads = pd.DataFrame({"t": t, "clock": clock, "period": 2})
    reads, runs = running_segments(reads, cfg)
    assert len(runs) == 1
    assert runs["t0"].iloc[0] == pytest.approx(10.0, abs=1.0)
    assert runs["t1"].iloc[0] == pytest.approx(39.5)
    assert not reads.loc[reads["t"] < 9, "running"].any()
    gt = game_time(np.array([20.0]), runs, cfg)
    # period 2, clock ~ 290 left -> 600 + 310
    assert gt[0] == pytest.approx(600 + 310, abs=1.0)


def test_runs_out_of_game_order_are_dropped():
    from playread.cv.scoreboard import drop_out_of_order

    # Q2 (long), halftime highlights (short, periods 1 and 3, clocks jumping), Q3 (long)
    runs = pd.DataFrame(
        {
            "t0": [0, 100, 400, 405, 410, 500, 600],
            "t1": [90, 200, 403, 408, 413, 580, 690],
            "period": [2, 2, 1, 3, 1, 3, 3],
            "clock0": [600, 500, 419, 463, 30, 600, 520],
            "clock1": [510, 400, 416, 460, 27, 520, 430],
        }
    )
    assert drop_out_of_order(runs)["t0"].tolist() == [0, 100, 500, 600]
