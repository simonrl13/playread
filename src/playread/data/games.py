"""Resolve a SportVU game name / id to local files, downloading what's missing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from playread.data import sportvu
from playread.data.download import download_pbp, download_sportvu_game, validate_game_stem

ROOT = Path(__file__).resolve().parents[3]
RAW_SPORTVU = ROOT / "data/raw/sportvu"
RAW_PBP = ROOT / "data/raw/pbp"
INTERIM_SPORTVU = ROOT / "data/interim/sportvu"


@dataclass(frozen=True)
class GameFiles:
    tracking_json: Path
    pbp_csv: Path | None


def resolve_game_json(
    game: str,
    raw_dir: Path = RAW_SPORTVU,
    interim_dir: Path = INTERIM_SPORTVU,
    download: bool = True,
) -> Path:
    """`game` is an archive name (01.01.2016.CHA.at.TOR) or an extracted 10-digit game id."""
    if re.fullmatch(r"\d{10}", game):
        hits = sorted(interim_dir.glob(f"*/{game}.json"))
        if not hits:
            raise FileNotFoundError(
                f"game id {game} not found under {interim_dir}; pass the archive name "
                "(e.g. 01.01.2016.CHA.at.TOR) the first time"
            )
        return hits[0]
    stem = validate_game_stem(game)
    archive = raw_dir / f"{stem}.7z"
    if not archive.exists():
        if not download:
            raise FileNotFoundError(f"{archive} not found (downloads disabled)")
        download_sportvu_game(stem, raw_dir)
    return sportvu.extract_archive(archive, interim_dir)


def resolve_game(game: str, *, download: bool = True, with_pbp: bool = True) -> GameFiles:
    js = resolve_game_json(game, download=download)
    pbp = None
    if with_pbp:
        game_id = js.stem
        pbp = RAW_PBP / f"{game_id}.csv"
        if not pbp.exists():
            if not download:
                raise FileNotFoundError(f"{pbp} not found (downloads disabled)")
            download_pbp(game_id, RAW_PBP)
    return GameFiles(js, pbp)
