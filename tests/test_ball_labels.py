import pandas as pd
import pytest

from playread.cv.ball_labels import BallChainConfig, gaps, label_chain
from playread.labeling.review import BallCheckApp
from playread.labeling.schema import LabelError
from playread.labeling.store import LabelStore


def _c(frame, x, conf, y=300.0):
    return dict(frame=frame, conf=conf, x0=x - 8, y0=y - 8, x1=x + 8, y1=y + 8)


def test_chain_follows_the_ball_and_rescues_weak_candidates():
    rows = [_c(f, 100 + 5 * f, 0.7) for f in range(30) if f not in (10, 11, 20)]
    rows += [_c(10, 151, 0.12), _c(20, 900, 0.6)]  # nearly missed ball; a head far away
    r = label_chain(pd.DataFrame(rows), BallChainConfig())
    kind = r.set_index("frame")["kind"]
    assert kind[10] == "weak" and kind[9] == "anchor"
    assert (r["x0"] < 500).all()
    g = gaps(r, 10)
    assert g["frame"].tolist() == [11, 20]
    assert g["x0"].iloc[0] == pytest.approx(100 + 55 - 8)


def test_weak_candidate_off_the_line_is_not_a_label():
    rows = [_c(f, 100, 0.7) for f in range(10) if f != 5] + [_c(5, 140, 0.3)]
    r = label_chain(pd.DataFrame(rows), BallChainConfig())
    assert "weak" not in set(r["kind"])


def test_ball_check_hides_the_source_and_saves_the_answer(tmp_path):
    items = [dict(key="b0001", source="old", conf=0.4)]
    app = BallCheckApp(items, tmp_path, LabelStore("g", root=tmp_path), "t")
    assert app.item_list() == [{"key": "b0001", "labeled": False}]
    app.submit("b0001", {"ball": "yes", "elapsed_s": 1.5})
    rec = app.store.latest("ball_check")["b0001"]
    assert rec["labels"]["ball"] == "yes" and rec["pred"] == {"source": "old", "conf": 0.4}
    with pytest.raises(LabelError):
        app.submit("b0001", {"ball": "maybe", "elapsed_s": 1})
