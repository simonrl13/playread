"""Download a public Roboflow Universe dataset export (zip) and extract it.

    uv run python scripts/fetch_roboflow.py WORKSPACE/PROJECT [--version N] [--format yolov8]
    uv run python scripts/fetch_roboflow.py WORKSPACE/PROJECT --info

The API key is read from ROBOFLOW_API_KEY (environment or .env). It is never printed, and
error messages never include a URL that carries it. Archives go to data/raw/roboflow/ and are
extracted into a fresh directory; nothing inside them is executed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

API = "https://api.roboflow.com"
OUT = Path("data/raw/roboflow")


def api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY", "")
    env = Path(".env")
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("ROBOFLOW_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        sys.exit("ROBOFLOW_API_KEY not set (environment or .env)")
    return key


def get_json(path: str, key: str) -> dict:
    url = f"{API}/{path}?" + urllib.parse.urlencode({"api_key": key})
    try:
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed https API)
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"Roboflow API error {e.code} for {path}")


def safe_extract(zip_path: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            target = (dest / m.filename).resolve()
            if not target.is_relative_to(root):
                sys.exit(f"unsafe path in archive: {m.filename}")
        z.extractall(dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "project", help="workspace/project, e.g. roboflow-jvuqo/basketball-court-detection-2"
    )
    ap.add_argument("--version", type=int, help="dataset version (default: latest)")
    ap.add_argument("--format", default="yolov8")
    ap.add_argument("--info", action="store_true", help="print project info and exit")
    a = ap.parse_args()
    key = api_key()
    info = get_json(a.project, key)
    versions = sorted(int(v["id"].rsplit("/", 1)[1]) for v in info.get("versions", []))
    proj = info.get("project", {})
    if a.info:
        print(
            json.dumps(
                {
                    "name": proj.get("name"),
                    "type": proj.get("type"),
                    "images": proj.get("images"),
                    "classes": proj.get("classes"),
                    "versions": versions,
                },
                indent=1,
            )
        )
        return
    ver = a.version or (versions[-1] if versions else None)
    if ver is None:
        sys.exit("no versions available")
    exp = get_json(f"{a.project}/{ver}/{a.format}", key)
    link = exp.get("export", {}).get("link")
    if not link:
        sys.exit("export not ready; retry in a minute")
    if urllib.parse.urlparse(link).scheme != "https":
        sys.exit("refusing non-https export link")
    name = a.project.replace("/", "__")
    zip_path = OUT / f"{name}_v{ver}_{a.format}.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(link, timeout=600) as r, open(zip_path, "wb") as f:  # noqa: S310
            shutil.copyfileobj(r, f)
    except urllib.error.URLError as e:
        sys.exit(f"download failed: {getattr(e, 'code', e.reason)}")
    dest = OUT / f"{name}_v{ver}_{a.format}"
    safe_extract(zip_path, dest)
    print(f"{a.project} v{ver} -> {dest}")


if __name__ == "__main__":
    main()
