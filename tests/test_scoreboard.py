import numpy as np
import pandas as pd
import pytest

from tests import CV_SKIP

pytest.importorskip("cv2", reason=CV_SKIP)

from playread.cv.scoreboard import (  # noqa: E402
    ClockConfig,
    game_time,
    label_overtime,
    parse_clock,
    running_segments,
)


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


def _runs(rows):
    return pd.DataFrame(rows, columns=["t0", "t1", "period", "clock0", "clock1"])


def test_overtime_shown_as_4p_gets_period_5():
    cfg = ClockConfig()
    # 4th quarter in two runs (clock fully used), a break, then the scorebug still says 4
    # while an overtime clock runs from 5:00
    runs = _runs(
        [
            (0, 300, 4, 600, 300),
            (310, 610, 4, 300, 0),
            (800, 900, 4, 300, 200),
            (910, 1110, 4, 200, 0),
        ]
    )
    out = label_overtime(runs, cfg)
    assert out["period"].tolist() == [4, 4, 5, 5]
    gt = game_time(np.array([800.0, 1110.0]), out, cfg)
    assert gt == pytest.approx([2400.0, 2700.0])  # 4 x 600 s, then 300 s of overtime


def test_stray_low_clock_does_not_start_overtime():
    cfg = ClockConfig()
    # mid 4th quarter a stray run reads 0:40 (a replay); later the real clock reads 5:00
    runs = _runs(
        [
            (0, 300, 4, 600, 300),
            (320, 330, 4, 40, 30),
            (400, 500, 4, 300, 200),
        ]
    )
    assert label_overtime(runs, cfg)["period"].tolist() == [4, 4, 4]
