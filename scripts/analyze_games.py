"""Run the whole Phase 1 pipeline on several SportVU games and print team PnR summaries.

    uv run python scripts/analyze_games.py --games 01.03.2016.CHI.at.TOR 01.04.2016.TOR.at.CLE

Per game: data/processed/<game_id>/. Combined tables: reports/summary/<name>.md (gitignored).
Keep games used for hand labels out of runs used to tune thresholds.
"""

from __future__ import annotations

import argparse

import pandas as pd

from playread.analysis import analyze_game
from playread.data.games import ROOT
from playread.plays import summary


def _md(title: str, df: pd.DataFrame) -> str:
    return f"## {title}\n\n```\n{df.round(2).to_string()}\n```\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--games", nargs="+", required=True)
    ap.add_argument("--name", default="summary")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args(argv)

    all_pnrs, health = [], []
    for g in args.games:
        a = analyze_game(g, download=not args.no_download)
        a.save()
        abbr, names = a.team_abbr, a.player_names
        p = a.pnrs.assign(
            game=g,
            defense_team=a.pnrs["defense_team_id"].map(abbr),
            ball_handler=a.pnrs["screenee_id"].map(names),
        )
        all_pnrs.append(p)
        poss = a.possessions
        types = poss["possession_type"].value_counts()
        health.append(
            {
                "game": g,
                "possessions": len(poss),
                **{t: int(types.get(t, 0)) for t in ("transition", "early_offense", "halfcourt")},
                "excluded": int((~poss["possession_type"].isin(summary_types())).sum()),
                "screens": len(a.screens),
                "pnrs": len(a.pnrs),
                "coverage_unknown": int((a.pnrs["coverage"] == "unknown").sum()),
                "outcome_unknown": int((a.pnrs["outcome"] == "unknown").sum()),
            }
        )
        print("done", g, flush=True)
    pnrs = pd.concat(all_pnrs, ignore_index=True)
    known = pnrs[pnrs["coverage"] != "unknown"]
    text = [f"# PnR summary ({len(args.games)} games, {len(pnrs)} PnRs)\n"]
    text.append(_md("Pipeline health per game", pd.DataFrame(health).set_index("game")))
    text.append(_md("Coverage by defense team (share)", summary.coverage_by_team(pnrs)))
    text.append(_md("Coverage by defense team and side", summary.coverage_by_team_side(known)))
    text.append(_md("Coverage vs ball handler (n >= 3)", summary.coverage_vs_ball_handler(known)))
    text.append(_md("Outcome by coverage", summary.outcome_by_coverage(known)))
    out = ROOT / "reports/summary" / f"{args.name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
    print("wrote", out)


def summary_types() -> tuple[str, ...]:
    return ("transition", "early_offense", "halfcourt")


if __name__ == "__main__":
    main()
