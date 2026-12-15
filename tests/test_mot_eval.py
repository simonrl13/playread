import numpy as np
import pandas as pd
import pytest

from playread.tracking.mot_eval import iou_matrix, mot_metrics, read_mot, tracker_predictions


def boxes(rows):
    """rows: (frame, id, x) -> 10x20 boxes at x, y=0."""
    return pd.DataFrame(
        [{"frame": f, "id": i, "x0": x, "y0": 0.0, "x1": x + 10, "y1": 20.0} for f, i, x in rows]
    )


def two_people(n=10):
    return [(f, "A", 0.0) for f in range(n)] + [(f, "B", 100.0) for f in range(n)]


def test_iou():
    m = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert m[0] == pytest.approx([1.0, 1 / 3, 0.0])


def test_perfect_tracking():
    gt = boxes(two_people())
    pred = boxes([(f, f"t{i}", x) for f, i, x in two_people()])
    m = mot_metrics(gt, pred)
    assert m["mota"] == 1 and m["idf1"] == 1 and m["id_switches"] == 0
    assert m["motp"] == pytest.approx(0.0) and m["mostly_tracked"] == 1


def test_one_id_switch_mid_sequence():
    gt = boxes(two_people(10))
    # person A's track changes id at frame 5 (a new track takes over)
    pred = boxes(
        [(f, "t1" if f < 5 else "t3", 0.0) for f in range(10)]
        + [(f, "t2", 100.0) for f in range(10)]
    )
    m = mot_metrics(gt, pred, fps=1.0)
    assert m["id_switches"] == 1
    assert m["mota"] == pytest.approx(1 - 1 / 20)
    # IDF1: A matched to t1 (5 frames) -> IDTP = 5 + 10 = 15; 2*15 / (20 + 20)
    assert m["idf1"] == pytest.approx(0.75)
    assert m["id_switches_per_min"] == pytest.approx(1 / (10 / 60))


def test_id_swap_between_two_people_counts_two_switches():
    gt = boxes(two_people(6))
    pred = boxes(
        [(f, "t1" if f < 3 else "t2", 0.0) for f in range(6)]
        + [(f, "t2" if f < 3 else "t1", 100.0) for f in range(6)]
    )
    m = mot_metrics(gt, pred)
    assert m["id_switches"] == 2
    assert m["idf1"] == pytest.approx(0.5)


def test_misses_false_positives_and_fragmentation():
    gt = boxes([(f, "A", 0.0) for f in range(10)])
    # tracked 0-3, missed 4-5, tracked again 6-9 with the same id; one ghost box at frame 2
    pred = boxes([(f, "t1", 0.0) for f in range(10) if f not in (4, 5)] + [(2, "g", 300.0)])
    m = mot_metrics(gt, pred)
    assert (m["tp"], m["fn"], m["fp"]) == (8, 2, 1)
    assert m["fragmentations"] == 1 and m["id_switches"] == 0
    assert m["mota"] == pytest.approx(1 - 3 / 10)


def test_late_first_match_is_not_a_fragmentation():
    gt = boxes([(f, "A", 0.0) for f in range(6)])
    pred = boxes([(f, "t1", 0.0) for f in range(2, 6)])
    m = mot_metrics(gt, pred)
    assert m["fragmentations"] == 0 and m["fn"] == 2


def test_keeps_previous_match_when_two_predictions_overlap():
    gt = boxes([(f, "A", 0.0) for f in range(4)])
    # a duplicate box (slightly better aligned at frame 2) must not steal the match
    pred = boxes([(f, "t1", 1.0) for f in range(4)] + [(2, "t9", 0.0)])
    m = mot_metrics(gt, pred)
    assert m["id_switches"] == 0 and m["fp"] == 1


def test_distance_mode_in_meters():
    gt = pd.DataFrame({"frame": [0, 1], "id": ["A", "A"], "x": [0.0, 1.0], "y": [0.0, 0.0]})
    pred = pd.DataFrame({"frame": [0, 1], "id": [7, 7], "x": [0.3, 2.5], "y": [0.0, 0.0]})
    m = mot_metrics(gt, pred, mode="dist", thr=1.0)
    assert (m["tp"], m["fn"], m["fp"]) == (1, 1, 1)
    assert m["motp"] == pytest.approx(0.3)


def test_read_mot_and_tracker_predictions(tmp_path):
    (tmp_path / "gt.txt").write_text(
        "1,1,10,20,30,40,1,1,1.0\n1,2,0,0,5,5,0,1,1.0\n2,1,12,20,30,40,1,1,0.5\n",
        encoding="utf-8",
    )
    g = read_mot(tmp_path / "gt.txt")
    assert len(g) == 2  # the ignored row is dropped
    assert g.iloc[0][["x0", "y0", "x1", "y1"]].tolist() == [10, 20, 40, 60]
    dets = pd.DataFrame(
        {
            "frame": [1, 1, 2],
            "cls": ["player", "ball", "player"],
            "x0": [1.0, 2, 3],
            "y0": [0.0, 0, 0],
            "x1": [5.0, 6, 7],
            "y1": [9.0, 9, 9],
            "trk_botsort": [4, 5, -1],
        }
    )
    p = tracker_predictions(dets, "botsort")
    assert len(p) == 1 and p.iloc[0]["id"] == "4"
    assert np.isfinite(mot_metrics(g, p)["mota"])
