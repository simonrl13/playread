"""Download raw SportVU archives and play-by-play CSVs for the 2015-16 SportVU games.

- tracking: github.com/linouk23/NBA-Player-Movements (raw .7z)
- play-by-play: github.com/sealneaward/nba-movement-data, data/events/<game_id>.csv (MIT)

Only fetches from fixed base URLs, with validated filenames (see SECURITY.md:
raw files, parsed by our own loaders — never the Hugging Face loader script).
"""

from __future__ import annotations

import re
import shutil
import urllib.request
from pathlib import Path

SPORTVU_BASE_URL = (
    "https://raw.githubusercontent.com/linouk23/NBA-Player-Movements/master/"
    "data/2016.NBA.Raw.SportVU.Game.Logs/"
)
PBP_BASE_URL = "https://raw.githubusercontent.com/sealneaward/nba-movement-data/master/data/events/"
GAME_ID_RE = re.compile(r"^\d{10}$")
# e.g. 01.01.2016.CHA.at.TOR
GAME_STEM_RE = re.compile(r"^\d{2}\.\d{2}\.\d{4}\.[A-Z]{3}\.at\.[A-Z]{3}$")


def validate_game_stem(stem: str) -> str:
    stem = stem.removesuffix(".7z")
    if not GAME_STEM_RE.fullmatch(stem):
        raise ValueError(f"not a SportVU game name like '01.01.2016.CHA.at.TOR': {stem!r}")
    return stem


def download_sportvu_game(stem: str, raw_dir: Path, *, overwrite: bool = False) -> Path:
    """Download `<stem>.7z` into `raw_dir` and return its path. Skips if present."""
    stem = validate_game_stem(stem)
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / f"{stem}.7z"
    if dest.exists() and not overwrite:
        return dest
    _fetch(SPORTVU_BASE_URL + f"{stem}.7z", dest)
    return dest


def download_pbp(game_id: str, raw_dir: Path, *, overwrite: bool = False) -> Path:
    """Download the play-by-play CSV for a 10-digit game id into `raw_dir`."""
    if not GAME_ID_RE.fullmatch(game_id):
        raise ValueError(f"not a 10-digit NBA game id: {game_id!r}")
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / f"{game_id}.csv"
    if dest.exists() and not overwrite:
        return dest
    _fetch(PBP_BASE_URL + f"{game_id}.csv", dest)
    return dest


def _fetch(url: str, dest: Path) -> None:
    if not (url.startswith(SPORTVU_BASE_URL) or url.startswith(PBP_BASE_URL)):
        raise ValueError(f"refusing to download from {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as f:  # noqa: S310 fixed https base URLs
        shutil.copyfileobj(resp, f)
    tmp.replace(dest)
