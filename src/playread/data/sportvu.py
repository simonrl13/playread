"""Load NBA SportVU (2015-16) games from the raw .7z archives into TrackingFrame.

Raw format (one JSON per game): {"gameid", "gamedate", "events": [...]}; each event has
"home"/"visitor" team info and "moments": [period, unix_ms, game_clock, shot_clock, None,
[[team_id, player_id, x_ft, y_ft, z_ft], ...]] at 25 Hz. The ball has team_id = player_id = -1.
Events overlap, so the same moment appears in several events; we dedupe by timestamp and
number frames globally per game, so an event's frames match the full game's frames.

SportVU coordinates: feet, origin at a court corner, x in [0, 94], y in [0, 50].
We convert to meters with origin at center court (x along the length, y direction kept).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import py7zr

from playread.court.spec import FT_TO_M, NBA
from playread.data.schema import BALL, COLUMN_NAMES, coerce

SPORTVU_HZ = 25.0
_JSON_NAME_RE = re.compile(r"^\d{10}\.json$")


def sportvu_to_court(x_ft, y_ft):
    """SportVU corner-origin feet -> center-origin meters. Works on scalars or arrays."""
    x = (np.asarray(x_ft, dtype=float) - NBA.half_length / FT_TO_M) * FT_TO_M
    y = (np.asarray(y_ft, dtype=float) - NBA.half_width / FT_TO_M) * FT_TO_M
    return x, y


def extract_archive(archive: Path, interim_dir: Path) -> Path:
    """Extract a SportVU .7z into a fresh `interim_dir/<stem>/` directory; return the JSON path.

    Refuses archives that contain anything but a single `<10 digits>.json` (SECURITY.md:
    treat downloads as data only). Reuses an existing extraction.
    """
    out_dir = interim_dir / archive.name.removesuffix(".7z")
    existing = sorted(out_dir.glob("*.json")) if out_dir.exists() else []
    if len(existing) == 1 and _JSON_NAME_RE.fullmatch(existing[0].name):
        return existing[0]
    with py7zr.SevenZipFile(archive, mode="r") as z:
        names = z.getnames()
        if len(names) != 1 or not _JSON_NAME_RE.fullmatch(names[0]):
            raise ValueError(f"unexpected archive contents in {archive.name}: {names[:5]}")
        out_dir.mkdir(parents=True, exist_ok=False)
        z.extractall(path=out_dir)
    return out_dir / names[0]


@dataclass
class SportVUGame:
    game_id: str
    game_date: str
    events: list[dict]
    teams: dict[str, dict] = field(default_factory=dict)  # team_id -> {name, abbreviation, side}
    players: dict[str, dict] = field(default_factory=dict)  # player_id -> {name, jersey, team_id}
    timestamps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))

    @property
    def t0_ms(self) -> int:
        return int(self.timestamps[0])

    def frame_of(self, unix_ms: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.timestamps, unix_ms)


def read_game(path: Path) -> SportVUGame:
    """Read a game from its extracted JSON."""
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    teams: dict[str, dict] = {}
    players: dict[str, dict] = {}
    ts: set[int] = set()
    for ev in raw["events"]:
        for side in ("home", "visitor"):
            team = ev[side]
            tid = str(team["teamid"])
            teams.setdefault(
                tid, {"name": team["name"], "abbreviation": team["abbreviation"], "side": side}
            )
            for p in team["players"]:
                players.setdefault(
                    str(p["playerid"]),
                    {
                        "name": f"{p['firstname']} {p['lastname']}",
                        "jersey": str(p["jersey"]),
                        "team_id": tid,
                    },
                )
        ts.update(m[1] for m in ev["moments"])
    return SportVUGame(
        game_id=str(raw["gameid"]),
        game_date=str(raw["gamedate"]),
        events=raw["events"],
        teams=teams,
        players=players,
        timestamps=np.array(sorted(ts), dtype=np.int64),
    )


def load_game(archive: Path, interim_dir: Path) -> SportVUGame:
    return read_game(extract_archive(archive, interim_dir))


def moments_to_frame(game: SportVUGame, moments: list) -> pd.DataFrame:
    """Convert raw moments to a TrackingFrame (deduped by timestamp, sorted by frame)."""
    seen: set[int] = set()
    rows: list[tuple] = []
    for period, unix_ms, game_clock, shot_clock, _, entities in moments:
        if unix_ms in seen:
            continue
        seen.add(unix_ms)
        for team_id, player_id, x, y, z in entities:
            rows.append((unix_ms, period, game_clock, shot_clock, team_id, player_id, x, y, z))
    cols = ["unix_ms", "period", "game_clock", "shot_clock", "tid", "pid", "x_ft", "y_ft", "z_ft"]
    raw = pd.DataFrame(rows, columns=cols)

    is_ball = (raw["pid"] == -1).to_numpy()
    pid = raw["pid"].astype(str)
    x, y = sportvu_to_court(raw["x_ft"], raw["y_ft"])
    unix_ms = raw["unix_ms"].to_numpy(dtype=np.int64)
    jersey_map = {k: v["jersey"] for k, v in game.players.items()}

    df = pd.DataFrame(
        {
            "game_id": game.game_id,
            "frame": game.frame_of(unix_ms).astype(np.int64),
            "t": (unix_ms - game.t0_ms) / 1000.0,
            "entity_id": np.where(is_ball, BALL, pid),
            "team_id": np.where(is_ball, BALL, raw["tid"].astype(str)),
            "jersey": pid.map(jersey_map).where(~is_ball, None),
            "x": x,
            "y": y,
            # SportVU reports z = 0 for players; z is only meaningful for the ball.
            "z": np.where(is_ball, raw["z_ft"].to_numpy(dtype=float) * FT_TO_M, np.nan),
            "source": "sportvu",
            "conf": 1.0,
            "period": raw["period"].astype("int64"),
            "game_clock": raw["game_clock"].astype("float64"),
            "shot_clock": raw["shot_clock"].astype("float64"),  # null when shot clock is off
        }
    )
    df = coerce(df).sort_values(["frame", "team_id", "entity_id"], kind="stable")
    return df.reset_index(drop=True)[[*COLUMN_NAMES, "period", "game_clock", "shot_clock"]]


def game_frame(game: SportVUGame) -> pd.DataFrame:
    """The whole game as one TrackingFrame."""
    return moments_to_frame(game, [m for ev in game.events for m in ev["moments"]])


def event_frame(game: SportVUGame, event_index: int) -> pd.DataFrame:
    """One event (0-based position in the events list) as a TrackingFrame."""
    if not 0 <= event_index < len(game.events):
        raise IndexError(f"event index {event_index} out of range 0..{len(game.events) - 1}")
    moments = game.events[event_index]["moments"]
    if not moments:
        raise ValueError(f"event {event_index} has no tracking moments")
    return moments_to_frame(game, moments)
