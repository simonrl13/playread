import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pandas as pd
import pytest

from playread.court import NBA
from playread.labeling.evaluate import evaluate_pnrs, evaluate_possessions, match_frames
from playread.labeling.items import Item, clip_payload, pnr_queue, possession_queue
from playread.labeling.schema import LabelError, validate_pnr_label, validate_possession_label
from playread.labeling.server import LabelApp, make_handler
from playread.labeling.store import LabelStore
from tests.synthetic import pnr_scene

# --- schema ------------------------------------------------------------------------------


def test_possession_label_validation():
    ok = validate_possession_label(
        {"possession_type": "halfcourt", "ball_screens": [120, 100], "defense_set_frame": 90},
        (50, 200),
    )
    assert ok["ball_screens"] == [100, 120] and ok["defense_set_frame"] == 90
    with pytest.raises(LabelError):
        validate_possession_label({"possession_type": "fast"}, (0, 10))
    with pytest.raises(LabelError):
        validate_possession_label({"possession_type": "halfcourt", "ball_screens": [500]}, (0, 10))
    with pytest.raises(LabelError):
        validate_possession_label({}, (0, 10))


def test_pnr_label_validation():
    ok = validate_pnr_label(
        {"is_pnr": "yes", "coverage": "drop", "outcome": "pass_shot", "shot_zone": "corner3"}
    )
    assert ok["shot_zone"] == "corner3"
    with pytest.raises(LabelError):  # shot outcome needs a zone
        validate_pnr_label({"is_pnr": "yes", "outcome": "bh_shot"})
    with pytest.raises(LabelError):  # zone only for shots
        validate_pnr_label({"is_pnr": "yes", "outcome": "reset", "shot_zone": "rim"})
    with pytest.raises(LabelError):  # no coverage for a non-PnR
        validate_pnr_label({"is_pnr": "no", "coverage": "drop"})


# --- store -------------------------------------------------------------------------------


def test_store_latest_wins(tmp_path):
    st = LabelStore("g", root=tmp_path)
    st.append("pnr", "p1_f10", {"is_pnr": "no"}, pred={}, labeler="a")
    st.append("pnr", "p1_f10", {"is_pnr": "yes"}, pred={}, labeler="a")
    st.append("pnr", "p2_f20", {"is_pnr": "yes"}, pred={}, labeler="a")
    latest = st.latest("pnr")
    assert latest["p1_f10"]["labels"]["is_pnr"] == "yes" and len(latest) == 2
    assert len(st.path("pnr").read_text(encoding="utf-8").splitlines()) == 3


# --- queues / payload -----------------------------------------------------------------------


def _poss_table():
    return pd.DataFrame(
        {
            "possession_id": [0, 1, 2, 3],
            "period": 1,
            "offense_team_id": "O",
            "defense_team_id": "D",
            "possession_type": ["transition", "halfcourt", "halfcourt", "unknown"],
            "start_frame": [0, 100, 200, 300],
            "terminal_frame": [50, 150, 250, 350],
            "end_frame": [60, 160, 260, 360],
            "attack_side": 1,
            "gain_frame": [5, 105, 205, 305],
            "defense_set_time": [float("nan"), 2.0, 1.0, float("nan")],
            "defense_set_frame": pd.array([pd.NA, 150, 225, pd.NA], dtype="Int64"),
        }
    )


def _screens():
    return pd.DataFrame(
        {
            "possession_id": [1, 1, 2],
            "frame": [120, 140, 230],
            "on_ball": [True, False, True],
        }
    )


def test_possession_queue_is_stratified_and_skips_unknown():
    q = possession_queue(_poss_table(), _screens(), n=10, seed=0)
    assert [it.pred["possession_type"] for it in q][:2] == ["transition", "halfcourt"]
    assert {it.possession_id for it in q} == {0, 1, 2}
    it1 = next(it for it in q if it.possession_id == 1)
    assert it1.pred["ball_screens"] == [120]  # on-ball only


def test_clip_payload_hides_predictions():
    trk, _, _ = pnr_scene()
    poss = pd.Series(
        {"period": 1, "attack_side": 1, "offense_team_id": "O", "defense_team_id": "D"}
    )
    it = Item("p0_f37", "pnr", 0, 0, 75, pred={"possession_type": "halfcourt"}, t0=37,
              roles={"o0": "BH"}, screen_xy=(4.8, 0.0))  # fmt: skip
    pl = clip_payload(it, trk, poss, NBA, {"O": "OFF", "D": "DEF"}, {"o0": "Ball Handler"})
    assert "pred" not in json.dumps(pl) and "halfcourt" not in json.dumps(pl)
    assert len(pl["frames"]) == 76 and pl["t0"] == 37
    bh = next(e for e in pl["entities"] if e["id"] == "o0")
    assert bh["role"] == "BH" and bh["side"] == "off" and len(bh["x"]) == 76
    assert next(e for e in pl["entities"] if e["id"] == "ball")["z"][0] == 1.0


def test_pnr_queue_roles():
    pnrs = pd.DataFrame(
        {
            "possession_id": [1],
            "frame": [130],
            "screenee_id": ["o0"],
            "screener_id": ["o1"],
            "screenee_def_id": ["d0"],
            "screener_def_id": [None],
            "x": [5.0],
            "y": [0.0],
            "possession_type": ["halfcourt"],
            "side": ["middle"],
            "dist_to_rim": [7.7],
        }
    )
    (it,) = pnr_queue(_poss_table(), pnrs, n=5, seed=0)
    assert it.key == "p1_f130" and it.f0 == 100 and it.f1 == 130 + 87
    assert it.roles == {"o0": "BH", "o1": "S", "d0": "BHD"}


# --- evaluation ----------------------------------------------------------------------------


def _rec(labels, source="tool"):
    return {"labels": labels, "source": source}


def test_match_frames_one_to_one():
    assert match_frames([100, 110], [105], tol=25) == 1
    assert match_frames([100], [200], tol=25) == 0


def test_evaluate_possessions():
    latest = {
        "p0": _rec(
            {
                "possession_type": "transition",
                "defense_never_set": True,
                "defense_set_frame": None,
                "ball_screens": [],
            }
        ),  # fmt: skip
        "p1": _rec(
            {
                "possession_type": "early_offense",
                "defense_never_set": False,
                "defense_set_frame": 175,
                "ball_screens": [118],
            }
        ),  # fmt: skip
        "p2": _rec({"possession_type": "halfcourt"}, source="review"),
    }
    e = evaluate_possessions(latest, _poss_table(), _screens())
    assert e.n == 3 and e.accuracy == pytest.approx(2 / 3)
    assert e.confusion.loc["early_offense", "halfcourt"] == 1
    assert e.defense_set["n"] == 1 and e.defense_set["median_abs_error_s"] == pytest.approx(1.0)
    # review labels carry no screen marks: only p0, p1 count -> 1 labelled, 1 detected, 1 hit
    assert (e.screens["labelled"], e.screens["detected"], e.screens["matched"]) == (1, 1, 1)


def test_evaluate_pnrs():
    latest = {
        "a": _rec({"is_pnr": "yes", "coverage": "switch", "outcome": "switch_mismatch"}),
        "b": _rec({"is_pnr": "no", "coverage": None, "outcome": None}),
        "c": _rec({"is_pnr": "unclear", "coverage": None, "outcome": None}),
    }
    e = evaluate_pnrs(latest)
    assert e.precision == pytest.approx(0.5) and e.n_unclear == 1
    assert e.coverage_counts["switch"] == 1


# --- server ------------------------------------------------------------------------------


@pytest.fixture
def server(tmp_path):
    trk, _, _ = pnr_scene()
    poss = _poss_table().iloc[[0]].assign(start_frame=0, terminal_frame=60, end_frame=75)
    it = Item("p0_f37", "pnr", 0, 0, 75, pred={}, t0=37, roles={"o0": "BH"})
    app = LabelApp(trk, poss, NBA, {"O": "OFF", "D": "DEF"}, {}, {"pnr": [it]},
                   LabelStore("g", root=tmp_path), labeler="test", token="secret")  # fmt: skip
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), None)
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = make_handler(app, port)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    yield port, app
    httpd.shutdown()
    httpd.server_close()


def _req(port, path, token="secret", body=None, host=None):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST" if body else "GET")
    r.add_header("X-Token", token)
    if host:
        r.add_header("Host", host)
    if body is not None:
        r.data = json.dumps(body).encode()
        r.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(r, timeout=5) as resp:
        return json.loads(resp.read())


def test_server_requires_token_and_local_host(server):
    port, _ = server
    assert _req(port, "/api/items?mode=pnr") == [{"key": "p0_f37", "labeled": False}]
    with pytest.raises(urllib.error.HTTPError) as e:
        _req(port, "/api/items?mode=pnr", token="wrong")
    assert e.value.code == 403
    with pytest.raises(urllib.error.HTTPError) as e:
        _req(port, "/api/items?mode=pnr", host=f"evil.example:{port}")
    assert e.value.code == 403


def test_server_label_roundtrip(server):
    port, app = server
    body = {"mode": "pnr", "key": "p0_f37", "labels": {"is_pnr": "yes", "coverage": "drop"}}
    assert _req(port, "/api/label", body=body)["ok"]
    assert app.store.latest("pnr")["p0_f37"]["labels"]["coverage"] == "drop"
    assert _req(port, "/api/item?mode=pnr&key=p0_f37")["existing"]["coverage"] == "drop"
    with pytest.raises(urllib.error.HTTPError) as e:
        _req(port, "/api/label", body={"mode": "pnr", "key": "p0_f37", "labels": {"is_pnr": "x"}})
    assert e.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as e:
        _req(port, "/api/label", body={"mode": "pnr", "key": "../etc", "labels": {}})
    assert e.value.code == 400
