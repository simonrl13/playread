"""Classify possessions and detect screens/PnRs for one SportVU game.

    uv run python scripts/analyze_game.py --game 01.01.2016.CHA.at.TOR

Writes data/processed/<game_id>/{possessions,screens}.parquet and prints the transition
rate per team.
"""

from __future__ import annotations

import argparse

import pandas as pd

from playread.analysis import analyze_game


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--game", required=True)
    ap.add_argument("--possession-config", default="possessions")
    ap.add_argument("--screen-config", default="screens")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args(argv)

    a = analyze_game(
        args.game,
        possession_config=args.possession_config,
        screen_config=args.screen_config,
        download=not args.no_download,
    )
    out = a.save()
    p, s = a.possessions, a.screens
    pd.set_option("display.width", 200)
    print(f"game {a.game.game_id}: {len(p)} possessions -> {out}")
    print(p["possession_type"].value_counts().to_string(), "\n")
    print("transition rate per team (transition / classified possessions):")
    print(a.transition_rates().round(3).to_string(index=False), "\n")
    print(f"screens: {len(s)}  (ball screens / PnR: {int(s['on_ball'].sum())})")
    print(s.groupby(["possession_type", "on_ball"]).size().rename("n").to_string())


if __name__ == "__main__":
    main()
