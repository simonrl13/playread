"""Render a random sample of classified possessions and detected PnRs to check by eye.

    uv run python scripts/render_checks.py --game 01.01.2016.CHA.at.TOR

Samples (fixed seed, no cherry-picking) up to --per-type possessions of each type and
--pnrs ball screens, writes GIFs to reports/checks/<game_id>/ plus an index.md.
"""

from __future__ import annotations

import argparse

import numpy as np

from playread.analysis import analyze_game
from playread.court import NBA
from playread.data.games import ROOT
from playread.report.checks import render_pnr, render_possession

TYPE_QUOTA = {"transition": 4, "early_offense": 3, "halfcourt": 3}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--game", required=True)
    ap.add_argument("--pnrs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args(argv)

    a = analyze_game(args.game, download=not args.no_download)
    a.save()
    rng = np.random.default_rng(args.seed)
    out = ROOT / "reports/checks" / a.game.game_id
    teams = a.game.teams
    poss = a.possessions.set_index("possession_id", drop=False)
    lines = [f"# Checks — game {a.game.game_id} (seed {args.seed})", "", "## Possessions", ""]
    lines += ["| file | id | Q | offense | type | gain→action (s) | def. back | first screen (s) |"]
    lines += ["|---|---|---|---|---|---|---|---|"]

    k = 0
    for ptype, n in TYPE_QUOTA.items():
        pool = poss[poss["possession_type"] == ptype]
        pick = rng.choice(pool.index.to_numpy(), size=min(n, len(pool)), replace=False)
        for pid in sorted(pick):
            r = poss.loc[pid]
            sc = a.screens[a.screens["possession_id"] == pid]
            k += 1
            f = out / "possessions" / f"{k:02d}_{ptype}_p{pid}.gif"
            render_possession(a.tracking, r, sc, teams, NBA, f)
            lines.append(
                f"| {f.name} | {pid} | {r.period} | {teams[r.offense_team_id]['abbreviation']} "
                f"| {ptype} | {r.time_to_action:.1f} | {r.defenders_back} "
                f"| {r.first_screen_time:.1f} |"
            )
            print("wrote", f)

    lines += ["", "## Pick-and-rolls", ""]
    lines += ["| file | possession | type | t0 frame | BH | S | BHD | SD | side | m to rim |"]
    lines += ["|---|---|---|---|---|---|---|---|---|---|"]
    pnrs = a.pnrs.reset_index(drop=True)
    pick = sorted(rng.choice(len(pnrs), size=min(args.pnrs, len(pnrs)), replace=False))
    names = {pid: v["name"] for pid, v in a.game.players.items()}
    for j, i in enumerate(pick, 1):
        p = pnrs.loc[i]
        r = poss.loc[p["possession_id"]]
        f = out / "pnr" / f"{j:02d}_p{p['possession_id']}_f{p['frame']}.gif"
        render_pnr(a.tracking, p, r, teams, NBA, f)
        lines.append(
            f"| {f.name} | {p['possession_id']} | {p['possession_type']} | {p['frame']} "
            f"| {names.get(p['screenee_id'], '?')} | {names.get(p['screener_id'], '?')} "
            f"| {names.get(p['screenee_def_id'], '?')} | {names.get(p['screener_def_id'], '?')} "
            f"| {p['side']} | {p['dist_to_rim']:.1f} |"
        )
        print("wrote", f)
    (out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("index:", out / "index.md")
    print(a.transition_rates().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
