"""Local labelling server (stdlib only). Binds to 127.0.0.1; every API call needs the
random session token printed at start-up, and the Host header must be the local address
(blocks other web pages / DNS rebinding from talking to it). Labels go to LabelStore.
"""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from urllib.parse import parse_qs, urlparse

import pandas as pd

from playread.court.spec import CourtSpec
from playread.labeling.items import Item, clip_payload
from playread.labeling.schema import (
    COVERAGES,
    IS_PNR,
    MODES,
    OUTCOMES,
    POSSESSION_TYPES,
    SHOT_OUTCOMES,
    SHOT_ZONES,
    LabelError,
    validate_pnr_label,
    validate_possession_label,
)
from playread.labeling.store import LabelStore

MAX_BODY = 64 * 1024


@dataclass
class LabelApp:
    tracking: pd.DataFrame
    possessions: pd.DataFrame
    spec: CourtSpec
    teams: dict[str, str]  # team_id -> abbreviation
    names: dict[str, str]  # entity_id -> player name
    queues: dict[str, list[Item]]
    store: LabelStore
    labeler: str
    token: str = ""

    def __post_init__(self):
        self.token = self.token or secrets.token_urlsafe(16)
        self._poss = self.possessions.set_index("possession_id", drop=False)
        self._items = {(m, it.key): it for m, q in self.queues.items() for it in q}

    def vocab(self) -> dict:
        return {
            "possession_types": POSSESSION_TYPES,
            "is_pnr": IS_PNR,
            "coverages": COVERAGES,
            "outcomes": OUTCOMES,
            "shot_outcomes": sorted(SHOT_OUTCOMES),
            "shot_zones": SHOT_ZONES,
        }

    def item_list(self, mode: str) -> list[dict]:
        done = self.store.latest(mode)
        return [{"key": it.key, "labeled": it.key in done} for it in self.queues.get(mode, [])]

    def item(self, mode: str, key: str) -> dict:
        it = self._items[(mode, key)]
        payload = clip_payload(
            it, self.tracking, self._poss.loc[it.possession_id], self.spec, self.teams, self.names
        )
        prev = self.store.latest(mode).get(key)
        payload["existing"] = prev["labels"] if prev else None
        return payload

    def submit(self, mode: str, key: str, labels: dict) -> dict:
        it = self._items.get((mode, key))
        if it is None:
            raise LabelError("unknown item")
        if mode == "possessions":
            clean = validate_possession_label(labels, (it.f0, it.f1))
        else:
            clean = validate_pnr_label(labels)
        return self.store.append(mode, key, clean, pred=it.pred, labeler=self.labeler)


def secure_base(token_of, port: int):
    """BaseHTTPRequestHandler subclass with the guard every local tool server uses: the Host
    header must be the local address (blocks DNS rebinding), /api/ calls need the session
    token, responses are no-store / nosniff. `token_of()` returns the current token."""
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Secure(BaseHTTPRequestHandler):
        server_version = "playread-label"

        def log_message(self, fmt, *args):  # quiet: no request logging to the console
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode("utf-8"))

        def _guard(self) -> bool:
            if self.headers.get("Host") not in allowed_hosts:
                self._json(HTTPStatus.FORBIDDEN, {"error": "bad host"})
                return False
            if urlparse(self.path).path.startswith("/api/"):
                if not secrets.compare_digest(self.headers.get("X-Token", ""), token_of()):
                    self._json(HTTPStatus.FORBIDDEN, {"error": "bad token"})
                    return False
            return True

    return Secure


def make_handler(app: LabelApp, port: int):
    page = resources.files("playread.labeling").joinpath("static/label.html").read_bytes()

    class Handler(secure_base(lambda: app.token, port)):
        def do_GET(self):
            if not self._guard():
                return
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            mode = q.get("mode", "")
            if u.path == "/":
                self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
            elif u.path == "/api/meta":
                self._json(
                    HTTPStatus.OK,
                    {
                        "game_id": app.store.game_id,
                        "labeler": app.labeler,
                        "modes": [m for m in MODES if app.queues.get(m)],
                        "vocab": app.vocab(),
                    },
                )
            elif u.path == "/api/items" and mode in MODES:
                self._json(HTTPStatus.OK, app.item_list(mode))
            elif u.path == "/api/item" and mode in MODES and (mode, q.get("key")) in app._items:
                self._json(HTTPStatus.OK, app.item(mode, q["key"]))
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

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
                rec = app.submit(body.get("mode"), body.get("key"), body.get("labels") or {})
            except (LabelError, json.JSONDecodeError, AttributeError, TypeError) as e:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
                return
            self._json(HTTPStatus.OK, {"ok": True, "key": rec["key"]})

    return Handler


def serve(app: LabelApp, port: int = 8765) -> None:
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app, port))
    print(
        f"labelling {app.store.game_id} — open http://127.0.0.1:{port}/#token={app.token}",
        flush=True,
    )
    print(f"labels -> {app.store.dir}   (Ctrl+C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
