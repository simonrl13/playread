"""Minimal client for a LOCAL CVAT server (REST API): projects, tasks from local images,
pre-label upload, annotation download.

NBB footage must stay on this machine (SECURITY.md), so the client refuses any host other
than localhost. Credentials come from .env (CVAT_URL, CVAT_USERNAME, CVAT_PASSWORD) and are
never printed.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def read_env(path: Path = Path(".env")) -> dict[str, str]:
    env = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env | {k: v for k, v in os.environ.items() if k.startswith("CVAT_")}


class CvatClient:
    def __init__(self, url: str, username: str, password: str, timeout: float = 120.0):
        if urlparse(url).hostname not in LOCAL_HOSTS:
            raise ValueError("CVAT must run locally (footage never leaves this machine)")
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.s = requests.Session()
        r = self.s.post(
            f"{self.url}/api/auth/login",
            json={"username": username, "password": password},
            timeout=timeout,
        )
        if r.status_code != 200:
            raise RuntimeError(f"CVAT login failed ({r.status_code})")
        self.s.headers["Authorization"] = f"Token {r.json()['key']}"

    @classmethod
    def from_env(cls) -> CvatClient:
        e = read_env()
        missing = [k for k in ("CVAT_URL", "CVAT_USERNAME", "CVAT_PASSWORD") if not e.get(k)]
        if missing:
            raise RuntimeError(f"missing in .env: {', '.join(missing)}")
        return cls(e["CVAT_URL"], e["CVAT_USERNAME"], e["CVAT_PASSWORD"])

    def _req(self, method: str, path: str, **kw) -> requests.Response:
        r = self.s.request(method, f"{self.url}/api/{path}", timeout=self.timeout, **kw)
        if r.status_code >= 400:
            raise RuntimeError(f"CVAT {method} {path}: {r.status_code} {r.text[:500]}")
        return r

    def get_all(self, path: str, **params) -> list[dict]:
        out, page = [], 1
        while True:
            r = self._req("GET", path, params={**params, "page": page, "page_size": 100}).json()
            out += r["results"]
            if not r.get("next"):
                return out
            page += 1

    # projects / labels
    def project(self, name: str, labels: list[dict]) -> int:
        for p in self.get_all("projects", name=name):
            if p["name"] == name:
                return p["id"]
        return self._req("POST", "projects", json={"name": name, "labels": labels}).json()["id"]

    def labels(self, project_id: int) -> list[dict]:
        return self.get_all("labels", project_id=project_id)

    # tasks
    def task_by_name(self, project_id: int, name: str) -> int | None:
        for t in self.get_all("tasks", project_id=project_id, name=name):
            if t["name"] == name:
                return t["id"]
        return None

    def create_task(
        self,
        project_id: int,
        name: str,
        images: list[Path],
        subset: str,
        segment_size: int | None = None,
    ) -> int:
        """`segment_size` = frames per job (CVAT's default: one job for the whole task)."""
        body = {"name": name, "project_id": project_id, "subset": subset}
        if segment_size:
            body["segment_size"] = segment_size
        tid = self._req("POST", "tasks", json=body).json()["id"]
        files = [
            (f"client_files[{i}]", (p.name, p.open("rb"), "image/jpeg"))
            for i, p in enumerate(sorted(images))
        ]
        try:
            r = self._req(
                "POST",
                f"tasks/{tid}/data",
                files=files,
                data={"image_quality": 95, "sorting_method": "lexicographical"},
            ).json()
            self.wait_request(r["rq_id"])
        except Exception:
            self._req("DELETE", f"tasks/{tid}")  # don't leave an empty task behind
            raise
        finally:
            for _, (_, fh, _) in files:
                fh.close()
        return tid

    def wait_request(self, rq_id: str, poll: float = 2.0) -> None:
        while True:
            st = self._req("GET", f"requests/{rq_id}").json()
            if st["status"] == "finished":
                return
            if st["status"] == "failed":
                raise RuntimeError(f"CVAT request failed: {st.get('message', '')[:500]}")
            time.sleep(poll)

    def frame_names(self, task_id: int) -> list[str]:
        meta = self._req("GET", f"tasks/{task_id}/data/meta").json()
        return [Path(f["name"]).name for f in meta["frames"]]

    def put_shapes(self, task_id: int, shapes: list[dict]) -> None:
        body = {"version": 0, "tags": [], "shapes": shapes, "tracks": []}
        self._req("PUT", f"tasks/{task_id}/annotations", json=body)

    def update_shapes(self, task_id: int, shapes: list[dict]) -> None:
        """Change existing shapes in place (matched by id; skeletons with their elements)."""
        body = {"version": 0, "tags": [], "shapes": shapes, "tracks": []}
        self._req("PATCH", f"tasks/{task_id}/annotations", params={"action": "update"}, json=body)

    def get_annotations(self, task_id: int) -> dict:
        return self._req("GET", f"tasks/{task_id}/annotations").json()
