"""Confirm mode for video PnR candidates (local only): each candidate is a short clip of
pre-rendered JPEG frames (scripts/video_pnr.py render); the person answers real PnR yes /
no / unclear, optionally the coverage, and the page reports the seconds spent on the item.
Labels go to data/labels/<game_id>/video_pnr.jsonl (append-only, latest wins).
Same guard as the labelling server: 127.0.0.1 only, Host check, session token on /api/.
"""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import dataclass
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from playread.labeling.schema import COVERAGES, IS_PNR, LabelError, validate_confirm_label
from playread.labeling.server import MAX_BODY, secure_base
from playread.labeling.store import LabelStore

MODE = "video_pnr"
_KEY = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


@dataclass
class ConfirmApp:
    candidates: pd.DataFrame  # key, t, clock_label, screenee_id, screener_id, n_frames
    clips_dir: Path
    fps: float
    store: LabelStore
    labeler: str
    token: str = ""

    def __post_init__(self):
        self.token = self.token or secrets.token_urlsafe(16)
        self.clips_dir = Path(self.clips_dir).resolve()
        self._c = self.candidates.set_index("key", drop=False)

    def item_list(self) -> list[dict]:
        done = self.store.latest(MODE)
        return [{"key": k, "labeled": k in done} for k in self._c.index]

    def item(self, key: str) -> dict:
        r = self._c.loc[key]
        prev = self.store.latest(MODE).get(key)
        return {
            "key": key,
            "clock": str(r["clock_label"]),
            "t": float(r["t"]),
            "n_frames": int(r["n_frames"]),
            "fps": self.fps,
            "existing": prev["labels"] if prev else None,
        }

    def frame(self, key: str, i: int) -> bytes:
        if key not in self._c.index or not 0 <= i < int(self._c.loc[key, "n_frames"]):
            raise LabelError("no such frame")
        p = (self.clips_dir / key / f"{i:03d}.jpg").resolve()
        if self.clips_dir not in p.parents:
            raise LabelError("bad path")
        return p.read_bytes()

    def submit(self, key: str, labels: dict) -> dict:
        if key not in self._c.index:
            raise LabelError("unknown item")
        clean = validate_confirm_label(labels)
        r = self._c.loc[key]
        pred = {
            "t": float(r["t"]),
            "screenee_id": r["screenee_id"],
            "screener_id": r["screener_id"],
        }
        return self.store.append(MODE, key, clean, pred=pred, labeler=self.labeler)


def make_confirm_handler(app: ConfirmApp, port: int):
    page = resources.files("playread.labeling").joinpath("static/confirm.html").read_bytes()

    class Handler(secure_base(lambda: app.token, port)):
        def do_GET(self):
            if not self._guard():
                return
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            key = q.get("key", "")
            try:
                if u.path == "/":
                    self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
                elif u.path == "/api/meta":
                    meta = {"game_id": app.store.game_id, "labeler": app.labeler}
                    vocab = {"is_pnr": IS_PNR, "coverages": COVERAGES}
                    self._json(HTTPStatus.OK, meta | {"vocab": vocab})
                elif u.path == "/api/items":
                    self._json(HTTPStatus.OK, app.item_list())
                elif u.path == "/api/item" and _KEY.match(key) and key in app._c.index:
                    self._json(HTTPStatus.OK, app.item(key))
                elif u.path == "/api/frame" and _KEY.match(key) and q.get("i", "").isdigit():
                    self._send(HTTPStatus.OK, app.frame(key, int(q["i"])), "image/jpeg")
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except (LabelError, OSError) as e:
                self._json(HTTPStatus.NOT_FOUND, {"error": str(e)})

        def do_POST(self):
            if not self._guard():
                return
            if urlparse(self.path).path != "/api/label":
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= MAX_BODY:
                self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "body size"})
                return
            try:
                body = json.loads(self.rfile.read(n))
                rec = app.submit(str(body.get("key")), body.get("labels") or {})
            except (LabelError, json.JSONDecodeError, AttributeError, TypeError) as e:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
                return
            self._json(HTTPStatus.OK, {"ok": True, "key": rec["key"]})

    return Handler


def serve_confirm(app: ConfirmApp, port: int = 8766) -> None:
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_confirm_handler(app, port))
    print(f"confirm {app.store.game_id} — open http://127.0.0.1:{port}/#token={app.token}")
    print(f"labels -> {app.store.path(MODE)}   (Ctrl+C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
