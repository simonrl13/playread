import numpy as np
import pandas as pd

from playread.labeling.ball_check import eval_items, live_frames, rescore, scores, spaced_sample


def cands(rows):
    return pd.DataFrame(rows, columns=["frame", "conf", "x0", "y0", "x1", "y1"])


def test_eval_items_asks_a_shared_spot_once_and_keeps_both_confidences():
    a = cands([(10, 0.9, 100, 100, 110, 110), (10, 0.2, 400, 300, 410, 310)])
    b = cands([(10, 0.6, 103, 101, 113, 111)])
    items = eval_items([10], {"a": a, "b": b})
    assert len(items) == 1
    assert items[0]["sources"] == {"a": 0.9, "b": 0.6}
    assert items[0]["x0"] == 100.0  # the first source's box is shown


def test_eval_items_asks_separately_when_sources_disagree_and_skips_empty_frames():
    a = cands([(10, 0.9, 100, 100, 110, 110)])
    b = cands([(10, 0.6, 600, 100, 610, 110)])
    items = eval_items([10, 20], {"a": a, "b": b})
    assert [i["sources"] for i in items] == [{"a": 0.9}, {"b": 0.6}]


def rec(ball):
    return {"labels": {"ball": ball, "elapsed_s": 1.0}}


def test_scores_count_frames_without_any_candidate_as_not_found():
    items = [
        dict(set="eval", key="k1", frame=1, sources={"a": 0.9, "b": 0.2}),
        dict(set="eval", key="k2", frame=2, sources={"a": 0.4}),
        dict(set="eval", key="k3", frame=3, sources={"b": 0.7}),
        dict(set="train", key="k4", frame=9, sources={"b": 0.3}),
    ]
    answers = {"k1": rec("yes"), "k2": rec("no"), "k3": rec("yes"), "k4": rec("unclear")}
    s = scores(items, [1, 2, 3, 4], answers, thresholds=(0.1, 0.5))  # frame 4: nothing found
    assert s["eval_frames"] == 4 and s["answered"] == 3
    assert s["a"]["conf>=0.1"] == dict(found_share=0.25, precision=0.5, yes=1, no=1, unclear=0)
    assert s["a"]["conf>=0.5"]["found_share"] == 0.25 and s["a"]["conf>=0.5"]["no"] == 0
    assert s["b"]["conf>=0.1"]["found_share"] == 0.5
    assert s["b"]["conf>=0.5"]["found_share"] == 0.25
    assert s["train"] == {"yes": 0, "no": 0, "unclear": 1}


def test_live_frames_and_spacing():
    runs = pd.DataFrame({"t0": [0.0, 10.0], "t1": [1.0, 11.0], "period": [1, 3]})
    lf = live_frames(runs, 10.0)
    assert len(lf) == 20 and set(lf["half"]) == {1, 2} and lf["stretch"].max() == 1
    got = spaced_sample(np.arange(100), 5, 10, np.random.default_rng(0))
    assert len(got) == 5 and min(np.diff(sorted(got))) >= 10


def test_rescore_reuses_answers_by_position_and_reports_unasked_spots():
    items = [
        dict(set="eval", key="k1", frame=1, x0=100, y0=100, x1=110, y1=110, sources={"a": 0.9}),
        dict(set="eval", key="k2", frame=2, x0=300, y0=300, x1=310, y1=310, sources={"a": 0.9}),
    ]
    answers = {"k1": rec("yes"), "k2": rec("no")}
    new = cands([(1, 0.8, 102, 101, 112, 111), (2, 0.7, 500, 500, 510, 510), (3, 0.2, 0, 0, 9, 9)])
    s = rescore(items, [1, 2, 3, 4], answers, new, thresholds=(0.1, 0.5))
    assert s["conf>=0.1"] == dict(
        found_share=0.25, precision=1.0, yes=1, no=0, unclear=0, unasked=2
    )
    assert s["conf>=0.5"]["unasked"] == 1
