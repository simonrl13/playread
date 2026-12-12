"""End-to-end analysis of one SportVU game: tracking -> possessions -> types -> screens."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from playread.config import load_config
from playread.court import NBA
from playread.data import pbp, sportvu
from playread.data.games import ROOT, resolve_game
from playread.data.schema import validate
from playread.plays.coverage import CoverageConfig, classify_pnrs
from playread.plays.outcomes import OutcomeConfig, pnr_outcomes
from playread.plays.possessions import PossessionConfig, classify_possessions, transition_rates
from playread.plays.screens import ScreenConfig

PROCESSED = ROOT / "data/processed"


@dataclass
class GameAnalysis:
    game: sportvu.SportVUGame
    tracking: pd.DataFrame
    possessions: pd.DataFrame
    screens: pd.DataFrame
    pnrs: pd.DataFrame  # ball screens + coverage (+ features) + outcome

    @property
    def team_abbr(self) -> dict[str, str]:
        return {t: v["abbreviation"] for t, v in self.game.teams.items()}

    @property
    def player_names(self) -> dict[str, str]:
        return {p: v["name"] for p, v in self.game.players.items()}

    def transition_rates(self) -> pd.DataFrame:
        r = transition_rates(self.possessions)
        r.insert(1, "team", r["offense_team_id"].map(lambda t: self.game.teams[t]["abbreviation"]))
        return r

    def save(self, out_dir: Path = PROCESSED) -> Path:
        d = out_dir / self.game.game_id
        d.mkdir(parents=True, exist_ok=True)
        self.possessions.to_parquet(d / "possessions.parquet")
        self.screens.to_parquet(d / "screens.parquet")
        self.pnrs.to_parquet(d / "pnrs.parquet")
        return d


def analyze_game(
    game: str,
    *,
    possession_config: str | Path = "possessions",
    screen_config: str | Path = "screens",
    coverage_config: str | Path = "coverage",
    outcome_config: str | Path = "outcomes",
    download: bool = True,
) -> GameAnalysis:
    files = resolve_game(game, download=download)
    g = sportvu.read_game(files.tracking_json)
    tracking = validate(sportvu.game_frame(g), spec=NBA)
    poss = pbp.possession_table(pbp.load_pbp(files.pbp_csv), tracking, NBA)
    pcfg = load_config(PossessionConfig, possession_config)
    scfg = load_config(ScreenConfig, screen_config)
    poss, screens = classify_possessions(tracking, poss, NBA, pcfg, scfg)
    pnrs = screens[screens["on_ball"].astype(bool)].reset_index(drop=True)
    pnrs["defense_team_id"] = pnrs["possession_id"].map(
        poss.set_index("possession_id")["defense_team_id"]
    )
    pnrs = classify_pnrs(tracking, poss, pnrs, NBA, load_config(CoverageConfig, coverage_config))
    pnrs = pnr_outcomes(pnrs, poss, tracking, NBA, load_config(OutcomeConfig, outcome_config))
    return GameAnalysis(g, tracking, poss, screens, pnrs)
