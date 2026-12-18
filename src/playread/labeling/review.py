"""Clip review (local only): watch a possession at half speed with the player rings drawn in,
press one key per answer, stop and come back any time.

Answers go to data/labels/<game_id>/clip_review.jsonl (append-only, latest wins), so a
restarted session continues at the first clip without an answer. Same guard as the labelling
server: 127.0.0.1 only, Host check, session token on /api/.
"""

from __future__ import annotations

import json
import math
import re
import secrets
from dataclasses import dataclass
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from playread.labeling.schema import LabelError, validate_ball_label, validate_review_label
from playread.labeling.server import MAX_BODY, secure_base
from playread.labeling.store import LabelStore

MODE = "clip_review"
_KEY = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass
class ReviewApp:
    clips: list[dict]  # key, duration_s, live_s, moments [{t, state, player}], title
    clips_dir: Path
    store: LabelStore
    labeler: str
    token: str = ""
    mode, page, media = MODE, "review.html", ("mp4", "video/mp4")

    def __post_init__(self):
        self.token = self.token or secrets.token_urlsafe(16)
        self.clips_dir = Path(self.clips_dir).resolve()
        self._c = {c["key"]: c for c in self.clips}

    def item_list(self) -> list[dict]:
        done = self.store.latest(self.mode)
        return [c | {"labeled": c["key"] in done} for c in self.clips]

    def file(self, key: str) -> bytes:
        if not _KEY.match(key) or key not in self._c:
            raise LabelError("unknown clip")
        return (self.clips_dir / f"{key}.{self.media[0]}").read_bytes()

    def submit(self, key: str, labels: dict) -> dict:
        c = self._c.get(key)
        if c is None:
            raise LabelError("unknown clip")
        clean, pred = self.check(c, labels)
        return self.store.append(self.mode, key, clean, pred=pred, labeler=self.labeler)

    def check(self, c: dict, labels: dict) -> tuple[dict, dict]:
        clean = validate_review_label(labels, c["duration_s"], len(c["moments"]))
        return clean, {"live_s": c["live_s"], "moments": c["moments"]}


class BallCheckApp(ReviewApp):
    """One picture, one question: is the circled thing the ball? `clips` entries need only a
    key; everything else in them is stored with the answer. The page gets the keys alone, so
    nothing hints at which model made the suggestion or how sure it was."""

    mode, page, media = "ball_check", "ball.html", ("jpg", "image/jpeg")

    def item_list(self) -> list[dict]:
        return [{"key": i["key"], "labeled": i["labeled"]} for i in super().item_list()]

    def check(self, c: dict, labels: dict) -> tuple[dict, dict]:
        return validate_ball_label(labels), {k: v for k, v in c.items() if k != "key"}


def make_review_handler(app: ReviewApp, port: int):
    page = resources.files("playread.labeling").joinpath(f"static/{app.page}").read_bytes()

    class Handler(secure_base(lambda: app.token, port)):
        def do_GET(self):
            if not self._guard():
                return
            u = urlparse(self.path)
            key = parse_qs(u.query).get("key", [""])[0]
            try:
                if u.path == "/":
                    self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
                elif u.path == "/api/items":
                    self._json(HTTPStatus.OK, app.item_list())
                elif u.path in ("/api/video", "/api/picture"):
                    self._send(HTTPStatus.OK, app.file(key), app.media[1])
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


def serve_review(app: ReviewApp, port: int = 8767) -> None:
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_review_handler(app, port))
    left = sum(not i["labeled"] for i in app.item_list())
    print(f"{left} of {len(app.clips)} left")
    print(f"open http://127.0.0.1:{port}/#token={app.token}   (Ctrl+C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval of a share."""
    if not n:
        return (float("nan"), float("nan"))
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((mid - half) / d, (mid + half) / d)


def review_scores(latest: dict[str, dict]) -> dict:
    """Records of `LabelStore.latest` -> ring jumps per possession and per 10 s, and the share
    right (with interval; "unclear" left out and counted) of ball holder, team, boundaries."""
    recs = list(latest.values())
    if not recs:
        return {"clips": 0}
    jumps = np.array([len(r["labels"]["jumps"]) for r in recs])
    live = sum(r["pred"]["live_s"] for r in recs)
    ball = pd.DataFrame(
        [
            (m["state"], a)
            for r in recs
            for m, a in zip(r["pred"]["moments"], r["labels"]["ball"], strict=True)
        ],
        columns=["state", "answer"],
    )

    def share(v: pd.Series, good: str = "yes") -> dict:
        known = v[v != "unclear"]
        k, n = int((known == good).sum()), len(known)
        lo, hi = wilson(k, n)
        return dict(right=k, n=n, unclear=len(v) - n, share=k / n if n else None, ci=[lo, hi])

    return dict(
        clips=len(recs),
        minutes=sum(r["labels"]["elapsed_s"] for r in recs) / 60,
        jumps_per_possession=float(jumps.mean()),
        clips_without_jump=int((jumps == 0).sum()),
        jumps_per_10s=float(jumps.sum() / live * 10) if live else None,
        ball=share(ball["answer"]),
        ball_held=share(ball.loc[ball["state"] == "held", "answer"]),
        ball_air=share(ball.loc[ball["state"] == "air", "answer"]),
        team=share(pd.Series([r["labels"]["team"] for r in recs])),
        bounds=share(pd.Series([r["labels"]["bounds"] for r in recs]), "ok"),
    )
