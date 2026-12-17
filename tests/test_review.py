import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from playread.labeling.review import MODE, ReviewApp, make_review_handler, review_scores, wilson
from playread.labeling.schema import LabelError, validate_review_label
from playread.labeling.store import LabelStore

GOOD = {
    "jumps": [2.5, 1.0],
    "team": "yes",
    "bounds": "ok",
    "ball": ["yes", "no"],
    "elapsed_s": 30,
}
CLIPS = [
    dict(
        key=k,
        duration_s=12.0,
        live_s=8.0,
        moments=[dict(t=1.0, state="held", player="A"), dict(t=3.0, state="air", player=None)],
    )
    for k in ("c00_p001", "c01_p002")
]


def test_review_label_validation():
    assert validate_review_label(GOOD, 12.0, 2)["jumps"] == [1.0, 2.5]
    for bad in (
        {"jumps": [40]},
        {"jumps": None},
        {"team": None},
        {"bounds": "maybe"},
        {"ball": ["yes"]},
        {"ball": ["yes", None]},
        {"elapsed_s": -1},
    ):
        with pytest.raises(LabelError):
            validate_review_label(GOOD | bad, 12.0, 2)


@pytest.fixture
def server(tmp_path):
    for c in CLIPS:
        (tmp_path / f"{c['key']}.mp4").write_bytes(b"video " + c["key"].encode())
    app = ReviewApp(CLIPS, tmp_path, LabelStore("g", root=tmp_path / "l"), "test", token="secret")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), None)
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = make_review_handler(app, port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield port, app
    httpd.shutdown()
    httpd.server_close()


def _call(port, path, body=None, token="secret", host=None):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}")
    r.add_header("X-Token", token)
    if host:
        r.add_header("Host", host)
    if body is not None:
        r.data = json.dumps(body).encode()
    with urllib.request.urlopen(r, timeout=5) as resp:
        return resp.read()


def test_review_server_saves_and_resumes(server, tmp_path):
    port, app = server
    assert b"Clip review" in _call(port, "/", token="")
    assert _call(port, "/api/video?key=c00_p001") == b"video c00_p001"
    _call(port, "/api/label", {"key": "c00_p001", "labels": GOOD})
    items = json.loads(_call(port, "/api/items"))
    assert [i["labeled"] for i in items] == [True, False]
    # a new session on the same folder continues where this one stopped
    again = ReviewApp(CLIPS, tmp_path, LabelStore("g", root=tmp_path / "l"), "test")
    assert [i["labeled"] for i in again.item_list()] == [True, False]


@pytest.mark.parametrize(
    ("path", "body", "kw", "code"),
    [
        ("/api/items", None, {"token": "wrong"}, 403),
        ("/api/items", None, {"host": "evil.example"}, 403),
        ("/api/video?key=..%2Fsecret", None, {}, 404),
        ("/api/label", {"key": "nope", "labels": GOOD}, {}, 400),
        ("/api/label", {"key": "c00_p001", "labels": {}}, {}, 400),
    ],
)
def test_review_server_refuses(server, path, body, kw, code):
    with pytest.raises(urllib.error.HTTPError) as e:
        _call(server[0], path, body, **kw)
    assert e.value.code == code


def test_review_scores(tmp_path):
    app = ReviewApp(CLIPS, tmp_path, LabelStore("g", root=tmp_path), "test")
    assert review_scores({}) == {"clips": 0}
    app.submit("c00_p001", GOOD)
    app.submit("c01_p002", GOOD | {"jumps": [], "ball": ["yes", "unclear"], "bounds": "end_wrong"})
    s = review_scores(app.store.latest(MODE))
    assert s["jumps_per_possession"] == 1 and s["clips_without_jump"] == 1
    assert s["jumps_per_10s"] == pytest.approx(1.25)
    assert (s["ball"]["right"], s["ball"]["n"], s["ball"]["unclear"]) == (2, 3, 1)
    assert s["ball_held"]["share"] == 1 and s["bounds"]["share"] == 0.5
    lo, hi = wilson(9, 10)
    assert 0.55 < lo < 0.62 and 0.97 < hi < 1
