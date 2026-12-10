"""Render classified possessions and detected PnRs to check by eye.

    uv run python scripts/render_checks.py --game 01.01.2016.CHA.at.TOR
    uv run python scripts/render_checks.py --game 01.01.2016.CHA.at.TOR --name recheck \\
        --possessions 04:133,05:1,06:25,07:151 --pnrs-at 111:49270,114:51441,160:73829

Default: a random sample (fixed seed, no cherry-picking) per possession type and --pnrs
ball screens. With --possessions / --pnrs-at, exactly those (label:possession_id and
possession_id:t0_frame). Writes GIFs to reports/checks/<game_id>/<name>/ plus index.md.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from playread.analysis import GameAnalysis, analyze_game
from playread.court import NBA
from playread.data.games import ROOT
from playread.report.checks import render_pnr, render_possession

TYPE_QUOTA = {"transition": 4, "early_offense": 3, "halfcourt": 3}


def _f(v) -> str:
    return "—" if pd.isna(v) else f"{v:.1f}"


def _md_table(df: pd.DataFrame) -> list[str]:
    rows = [[str(c) for c in df.columns], ["---"] * len(df.columns)]
    rows += [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in r] for r in df.to_numpy()]
    return ["| " + " | ".join(r) + " |" for r in rows]


def _possession_lines(a: GameAnalysis, picks: list[tuple[str, int]], out) -> list[str]:
    teams = a.game.teams
    poss = a.possessions.set_index("possession_id", drop=False)
    lines = [
        "| file | id | Q | offense | type | gain→action (s) | defense set (s) "
        "| D back / O ahead at crossing | first ball screen (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, pid in picks:
        r = poss.loc[pid]
        sc = a.screens[a.screens["possession_id"] == pid]
        ptype = r.possession_type + (f" ({r.transition_reason})" if r.transition_reason else "")
        f = out / "possessions" / f"{label}_{r.possession_type}_p{pid}.gif"
        render_possession(a.tracking, r, sc, teams, NBA, f)
        numbers = (
            f"{int(r.defenders_back)} / {int(r.attackers_ahead)}"
            if pd.notna(r.defenders_back)
            else "gained in frontcourt"
        )
        lines.append(
            f"| {f.name} | {pid} | {r.period} | {teams[r.offense_team_id]['abbreviation']} "
            f"| {ptype} | {_f(r.time_to_action)} | {_f(r.defense_set_time)} | {numbers} "
            f"| {_f(r.first_screen_time)} |"
        )
        print("wrote", f)
    return lines


def _pnr_lines(a: GameAnalysis, pnrs: pd.DataFrame, out) -> list[str]:
    poss = a.possessions.set_index("possession_id", drop=False)
    names = {pid: v["name"] for pid, v in a.game.players.items()}
    lines = [
        "| file | possession | type | t0 frame | BH | S | BHD | SD | side | m to rim |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for j, (_, p) in enumerate(pnrs.iterrows(), 1):
        r = poss.loc[p["possession_id"]]
        f = out / "pnr" / f"{j:02d}_p{p['possession_id']}_f{p['frame']}.gif"
        render_pnr(a.tracking, p, r, a.game.teams, NBA, f)
        lines.append(
            f"| {f.name} | {p['possession_id']} | {p['possession_type']} | {p['frame']} "
            f"| {names.get(p['screenee_id'], '?')} | {names.get(p['screener_id'], '?')} "
            f"| {names.get(p['screenee_def_id'], '?')} | {names.get(p['screener_def_id'], '?')} "
            f"| {p['side']} | {p['dist_to_rim']:.1f} |"
        )
        print("wrote", f)
    return lines


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--game", required=True)
    ap.add_argument("--name", default="", help="subfolder of reports/checks/<game_id>/")
    ap.add_argument("--pnrs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--possessions", default="", help="label:possession_id,...")
    ap.add_argument("--pnrs-at", default="", help="possession_id:t0_frame,...")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args(argv)

    a = analyze_game(args.game, download=not args.no_download)
    a.save()
    rng = np.random.default_rng(args.seed)
    out = ROOT / "reports/checks" / a.game.game_id / args.name
    poss = a.possessions.set_index("possession_id", drop=False)

    if args.possessions:
        pairs = (x.split(":") for x in args.possessions.split(","))
        picks = [(lab, int(pid)) for lab, pid in pairs]
    else:
        picks, k = [], 0
        for ptype, n in TYPE_QUOTA.items():
            pool = poss[poss["possession_type"] == ptype].index.to_numpy()
            for pid in sorted(rng.choice(pool, size=min(n, len(pool)), replace=False)):
                k += 1
                picks.append((f"{k:02d}", int(pid)))

    pnrs = a.pnrs.reset_index(drop=True)
    if args.pnrs_at:
        want = {tuple(map(int, x.split(":"))) for x in args.pnrs_at.split(",")}
        key = pd.Series(list(zip(pnrs["possession_id"], pnrs["frame"], strict=True)))
        hit = key.map(lambda k: (int(k[0]), int(k[1])) in want).to_numpy()
        chosen = pnrs[hit]
        missing = want - {(int(p), int(f)) for p, f in key[hit]}
        if missing:
            print("PnRs no longer detected:", sorted(missing))
    else:
        idx = sorted(rng.choice(len(pnrs), size=min(args.pnrs, len(pnrs)), replace=False))
        chosen = pnrs.loc[idx]

    lines = [f"# Checks — game {a.game.game_id} ({args.name or f'seed {args.seed}'})", ""]
    lines += ["## Possessions", "", *_possession_lines(a, picks, out)]
    lines += ["", "## Pick-and-rolls", "", *_pnr_lines(a, chosen, out)]
    rates = a.transition_rates().drop(columns="offense_team_id")
    lines += ["", "## Possession types per team", "", *_md_table(rates)]
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("index:", out / "index.md")
    print(rates.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
