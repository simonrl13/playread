import numpy as np
import pandas as pd
import pytest

from playread.tracking.pnr_eval import gt_to_video, match_events, parse_gt, precision_recall


def test_parse_gt_formats_and_notes():
    gt = parse_gt("# Q3\n3P 6:40\n3p 10:00  first play\n\n3P 0:45.2\n3P 12.5 slip\n")
    assert gt["period"].tolist() == [3, 3, 3, 3]
    assert gt["clock"].tolist() == pytest.approx([399.5, 599.5, 45.2, 12.5])
    assert gt["note"].tolist() == ["", "first play", "", "slip"]
    with pytest.raises(ValueError, match="line 1"):
        parse_gt("3P 6:75")
    with pytest.raises(ValueError, match="expected"):
        parse_gt("Q3 6:40")


def test_gt_to_video_through_runs():
    runs = pd.DataFrame(
        {
            "t0": [100.0, 200.0],
            "t1": [150.0, 260.0],
            "period": [3, 3],
            "clock0": [600.0, 550.0],
            "clock1": [550.0, 490.0],
        }
    )
    gt = pd.DataFrame({"period": [3, 3, 3, 2], "clock": [599.5, 520.0, 300.0, 500.0]})
    t = gt_to_video(gt, runs)["t"].to_numpy()
    assert t[:2] == pytest.approx([100.5, 230.0])
    assert np.isnan(t[2]) and np.isnan(t[3])  # no run covers it / other period


def test_matching_is_one_to_one():
    g2p, p2g = match_events([10.0, 11.0, 50.0], [10.5, 30.0], tol=2.0)
    assert g2p.tolist() == [0, -1, -1] and p2g.tolist() == [0, -1]
    pr = precision_recall([10.0, 11.0, 50.0], [10.5, 30.0], tol=2.0)
    assert pr["recall"] == pytest.approx(1 / 3) and pr["precision"] == pytest.approx(0.5)
