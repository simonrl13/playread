import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pandas as pd
import pytest

from playread.labeling.confirm import ConfirmApp, make_confirm_handler
from playread.labeling.schema import LabelError, validate_confirm_label
from playread.labeling.store import LabelStore


def test_confirm_label_validation():
    ok = validate_confirm_label({"is_pnr": "yes", "coverage": "drop", "elapsed_s": 4.2})
    assert ok["coverage"] == "drop" and ok["elapsed_s"] == 4.2
    with pytest.raises(LabelError):
        validate_confirm_label({"is_pnr": "no", "coverage": "drop", "elapsed_s": 1})
    with pytest.raises(LabelError):
        validate_confirm_label({"is_pnr": "yes", "elapsed_s": -1})
    with pytest.raises(LabelError):
        validate_confirm_label({"is_pnr": "maybe", "elapsed_s": 1})


@pytest.fixture
def server(tmp_path):
    clips = tmp_path / "clips"
    (clips / "3P_0640_f1").mkdir(parents=True)
    for i in range(2):
        (clips / "3P_0640_f1" / f"{i:03d}.jpg").write_bytes(b"\xff\xd8jpeg" + bytes([i]))
    (tmp_path / "secret.txt").write_text("nope")
    cands = pd.DataFrame(
        {"key": ["3P_0640_f1"], "t": [100.0], "clock_label": ["3P 6:40"],
         "screenee_id": ["a"], "screener_id": ["b"], "n_frames": [2]}
    )  # fmt: skip
    app = ConfirmApp(cands, clips, 10.0, LabelStore("g", root=tmp_path), "test", token="secret")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), None)
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = make_confirm_handler(app, port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield port, app
    httpd.shutdown()
    httpd.server_close()


def _get(port, path, token="secret", host=None):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}")
    r.add_header("X-Token", token)
    if host:
        r.add_header("Host", host)
    with urllib.request.urlopen(r, timeout=5) as resp:
        return resp.read()


def _post(port, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/api/label", method="POST")
    r.add_header("X-Token", "secret")
    r.add_header("Content-Type", "application/json")
    r.data = json.dumps(body).encode()
    with urllib.request.urlopen(r, timeout=5) as resp:
        return json.loads(resp.read())


def test_confirm_server_guard_frames_and_roundtrip(server):
    port, app = server
    assert json.loads(_get(port, "/api/items")) == [{"key": "3P_0640_f1", "labeled": False}]
    assert _get(port, "/api/frame?key=3P_0640_f1&i=1").endswith(b"\x01")
    for path, kw in [
        ("/api/items", {"token": "wrong"}),
        ("/api/items", {"host": f"evil.example:{port}"}),
    ]:
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(port, path, **kw)
        assert e.value.code == 403
    for path in ["/api/frame?key=3P_0640_f1&i=2", "/api/frame?key=..&i=0",
                 "/api/frame?key=../secret.txt&i=0"]:  # fmt: skip
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(port, path)
        assert e.value.code == 404
    labels = {"is_pnr": "yes", "coverage": "hedge", "elapsed_s": 3.5}
    assert _post(port, {"key": "3P_0640_f1", "labels": labels})["ok"]
    rec = app.store.latest("video_pnr")["3P_0640_f1"]
    assert rec["labels"]["coverage"] == "hedge" and rec["pred"]["screenee_id"] == "a"
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(port, {"key": "nope", "labels": labels})
    assert e.value.code == 400
