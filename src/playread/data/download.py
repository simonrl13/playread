"""Download raw SportVU archives from github.com/linouk23/NBA-Player-Movements.

Only fetches from a fixed base URL, with a validated filename (see SECURITY.md:
raw .7z files, parsed by our own loader — never the Hugging Face loader script).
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
    url = SPORTVU_BASE_URL + f"{stem}.7z"
    tmp = dest.with_suffix(".7z.part")
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as f:  # noqa: S310 fixed https base URL
        shutil.copyfileobj(resp, f)
    tmp.replace(dest)
    return dest
