"""Animate one SportVU event top-down.

    uv run python scripts/animate_possession.py --game 01.01.2016.CHA.at.TOR --event 3
    uv run python scripts/animate_possession.py --game 0021500492 --event 3   # once extracted

--game is either an archive name from linouk23/NBA-Player-Movements (downloaded into
data/raw/sportvu/ if missing) or a 10-digit game id that has already been extracted.
--event is the 0-based index into the game's events list.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from playread.court import NBA
from playread.data import sportvu
from playread.data.download import download_sportvu_game, validate_game_stem
from playread.data.schema import validate
from playread.report.animate import TeamStyle, animate_frames

ROOT = Path(__file__).resolve().parents[1]


def resolve_game_json(game: str, raw_dir: Path, interim_dir: Path, download: bool) -> Path:
    if re.fullmatch(r"\d{10}", game):
        hits = sorted(interim_dir.glob(f"*/{game}.json"))
        if not hits:
            sys.exit(
                f"game id {game} not found under {interim_dir}; "
                "pass the archive name (e.g. 01.01.2016.CHA.at.TOR) the first time"
            )
        return hits[0]
    stem = validate_game_stem(game)
    archive = raw_dir / f"{stem}.7z"
    if not archive.exists():
        if not download:
            sys.exit(f"{archive} not found (and --no-download given)")
        print(f"downloading {stem}.7z ...")
        download_sportvu_game(stem, raw_dir)
    return sportvu.extract_archive(archive, interim_dir)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--game", required=True)
    ap.add_argument("--event", type=int, required=True)
    ap.add_argument("--out", type=Path, help="output .gif/.mp4 (default: reports/animations/)")
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--stride", type=int, default=2, help="keep every n-th 25 Hz frame")
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/sportvu")
    ap.add_argument("--interim-dir", type=Path, default=ROOT / "data/interim/sportvu")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args(argv)

    path = resolve_game_json(args.game, args.raw_dir, args.interim_dir, not args.no_download)
    game = sportvu.read_game(path)
    df = validate(sportvu.event_frame(game, args.event), spec=NBA)

    home = next(t for t, v in game.teams.items() if v["side"] == "home")
    away = next(t for t, v in game.teams.items() if v["side"] == "visitor")
    styles = {
        home: TeamStyle(game.teams[home]["abbreviation"], "#1f4e9c"),
        away: TeamStyle(game.teams[away]["abbreviation"], "#c0392b"),
    }
    title = (
        f"{game.teams[away]['abbreviation']} @ {game.teams[home]['abbreviation']}  "
        f"{game.game_date}  game {game.game_id}  event {args.event} "
        f"(id {game.events[args.event]['eventId']})"
    )
    out = args.out or ROOT / "reports/animations" / f"{game.game_id}_event{args.event}.gif"
    animate_frames(df, NBA, out, fps=args.fps, stride=args.stride, team_styles=styles, title=title)
    n = df["frame"].nunique()
    print(f"wrote {out}  ({n} frames, {df['t'].max() - df['t'].min():.1f} s)")


if __name__ == "__main__":
    main()
