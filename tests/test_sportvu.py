import json
from pathlib import Path

import numpy as np
import pandas as pd
import py7zr
import pytest

from playread.court import FT_TO_M, NBA
from playread.data import sportvu
from playread.data.download import validate_game_stem
from playread.data.schema import BALL, validate

# --- feet -> meters, corner origin -> center origin ---------------------------------


def test_center_court_maps_to_origin():
    x, y = sportvu.sportvu_to_court(47.0, 25.0)
    assert (x, y) == pytest.approx((0.0, 0.0))


def test_corners_map_to_court_half_dimensions():
    x, y = sportvu.sportvu_to_court([0.0, 94.0], [0.0, 50.0])
    assert x == pytest.approx([-NBA.half_length, NBA.half_length])
    assert y == pytest.approx([-NBA.half_width, NBA.half_width])
    assert NBA.half_length == pytest.approx(14.3256)  # 47 ft
    assert NBA.half_width == pytest.approx(7.62)  # 25 ft


def test_rims_land_on_spec_rims():
    # SportVU rim centers are 5.25 ft from each baseline, at mid-width.
    x, y = sportvu.sportvu_to_court([5.25, 94 - 5.25], [25.0, 25.0])
    assert (x[0], y[0]) == pytest.approx(NBA.rim(-1))
    assert (x[1], y[1]) == pytest.approx(NBA.rim(1))


def test_distances_are_preserved_in_meters():
    # 10 ft apart in SportVU == 3.048 m apart on our court, regardless of position.
    x, y = sportvu.sportvu_to_court([12.0, 18.0], [30.0, 38.0])
    assert np.hypot(x[1] - x[0], y[1] - y[0]) == pytest.approx(10 * FT_TO_M)


# --- synthetic game -------------------------------------------------------------------

HOME, AWAY = 1610612761, 1610612766


def _team(tid, name, abbr, players):
    return {
        "name": name,
        "teamid": tid,
        "abbreviation": abbr,
        "players": [
            {"lastname": f"P{pid}", "firstname": "X", "playerid": pid, "jersey": j, "position": ""}
            for pid, j in players
        ],
    }


def _moment(unix_ms, clock, ball_xyz=(47.0, 25.0, 10.0), with_ball=True):
    ents = [[HOME, 1, 10.0, 20.0, 0.0], [AWAY, 2, 80.0, 30.0, 0.0]]
    if with_ball:
        ents.insert(0, [-1, -1, *ball_xyz])
    return [1, unix_ms, clock, 24.0, None, ents]


def synthetic_game_json() -> dict:
    home = _team(HOME, "Toronto Raptors", "TOR", [(1, "3")])
    away = _team(AWAY, "Charlotte Hornets", "CHA", [(2, "15")])
    m = [_moment(1000 + 40 * i, 720 - 0.04 * i) for i in range(4)]
    m.append(_moment(1000 + 40 * 4, 720 - 0.16, with_ball=False))
    return {
        "gameid": "0021500001",
        "gamedate": "2016-01-01",
        "events": [
            {"eventId": "1", "home": home, "visitor": away, "moments": m[:3]},
            # Overlaps event 1 on two moments, as real SportVU events do.
            {"eventId": "2", "home": home, "visitor": away, "moments": m[1:]},
            {"eventId": "3", "home": home, "visitor": away, "moments": []},
        ],
    }


@pytest.fixture
def game(tmp_path) -> sportvu.SportVUGame:
    p = tmp_path / "0021500001.json"
    p.write_text(json.dumps(synthetic_game_json()))
    return sportvu.read_game(p)


def test_read_game_metadata(game):
    assert game.game_id == "0021500001"
    assert game.teams[str(HOME)]["side"] == "home"
    assert game.players["2"] == {"name": "X P2", "jersey": "15", "team_id": str(AWAY)}
    assert list(game.timestamps) == [1000, 1040, 1080, 1120, 1160]


def test_game_frame_dedupes_overlapping_events(game):
    df = sportvu.game_frame(game)
    validate(df, spec=NBA)
    assert sorted(df["frame"].unique()) == [0, 1, 2, 3, 4]
    assert len(df) == 4 * 3 + 2  # last moment has no ball
    assert df.groupby("frame")["t"].first().tolist() == pytest.approx([0, 0.04, 0.08, 0.12, 0.16])


def test_rows_converted(game):
    df = sportvu.game_frame(game)
    ball = df[df["entity_id"] == BALL].iloc[0]
    assert ball["team_id"] == BALL
    assert (ball["x"], ball["y"]) == pytest.approx((0.0, 0.0))
    assert ball["z"] == pytest.approx(10 * FT_TO_M)
    assert ball["source"] == "sportvu" and ball["conf"] == 1.0
    assert pd.isna(ball["jersey"])

    p1 = df[(df["entity_id"] == "1") & (df["frame"] == 0)].iloc[0]
    assert p1["team_id"] == str(HOME) and p1["jersey"] == "3"
    assert np.isnan(p1["z"])  # player z is not meaningful
    assert (p1["x"], p1["y"]) == pytest.approx(((10 - 47) * FT_TO_M, (20 - 25) * FT_TO_M))


def test_event_frame_uses_global_frame_numbers(game):
    ev = sportvu.event_frame(game, 1)
    assert sorted(ev["frame"].unique()) == [1, 2, 3, 4]
    full = sportvu.game_frame(game).set_index(["frame", "entity_id"])
    sub = ev.set_index(["frame", "entity_id"])
    assert np.allclose(full.loc[sub.index, "x"], sub["x"])


def test_event_frame_errors(game):
    with pytest.raises(IndexError):
        sportvu.event_frame(game, 7)
    with pytest.raises(ValueError, match="no tracking"):
        sportvu.event_frame(game, 2)


# --- archives & downloads -------------------------------------------------------------


def _make_archive(path: Path, files: dict[str, str]) -> Path:
    with py7zr.SevenZipFile(path, "w") as z:
        for name, text in files.items():
            z.writestr(text, name)
    return path


def test_extract_archive_roundtrip(tmp_path):
    arc = _make_archive(
        tmp_path / "01.01.2016.CHA.at.TOR.7z",
        {"0021500001.json": json.dumps(synthetic_game_json())},
    )
    out = sportvu.extract_archive(arc, tmp_path / "interim")
    assert out == tmp_path / "interim" / "01.01.2016.CHA.at.TOR" / "0021500001.json"
    assert sportvu.read_game(out).game_id == "0021500001"
    assert sportvu.extract_archive(arc, tmp_path / "interim") == out  # cached


@pytest.mark.parametrize(
    "files",
    [
        {"evil.py": "print(1)"},
        {"0021500001.json": "{}", "extra.json": "{}"},
    ],
)
def test_extract_archive_rejects_unexpected_contents(tmp_path, files):
    arc = _make_archive(tmp_path / "x.7z", files)
    with pytest.raises(ValueError, match="unexpected archive contents"):
        sportvu.extract_archive(arc, tmp_path / "interim")
    assert not (tmp_path / "interim" / "x").exists()


@pytest.mark.parametrize("stem", ["01.01.2016.CHA.at.TOR", "01.01.2016.CHA.at.TOR.7z"])
def test_validate_game_stem_ok(stem):
    assert validate_game_stem(stem) == "01.01.2016.CHA.at.TOR"


@pytest.mark.parametrize("stem", ["../etc/passwd", "01.01.2016.CHA.at.TOR/../x", "foo", ""])
def test_validate_game_stem_rejects(stem):
    with pytest.raises(ValueError):
        validate_game_stem(stem)


# --- real data (only if downloaded) ---------------------------------------------------

REAL = Path(__file__).parents[1] / "data" / "raw" / "sportvu" / "01.01.2016.CHA.at.TOR.7z"


@pytest.mark.data
@pytest.mark.skipif(not REAL.exists(), reason="SportVU game not downloaded")
def test_real_game_validates(tmp_path):
    g = sportvu.load_game(REAL, Path(__file__).parents[1] / "data" / "interim" / "sportvu")
    df = sportvu.game_frame(g)
    validate(df, spec=NBA, margin=3.0)
    assert df["frame"].nunique() == len(g.timestamps)
    assert set(df["team_id"].unique()) == {*g.teams, BALL}
