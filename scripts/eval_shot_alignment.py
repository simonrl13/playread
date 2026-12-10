"""Evaluate play-by-play -> tracking alignment of shots.

    uv run python scripts/eval_shot_alignment.py --game 01.01.2016.CHA.at.TOR

For every field-goal attempt whose play-by-play description gives a distance ("16' Jump
Shot"), compare it with the shooter's distance to the nearer rim at the detected release
frame. Reports median absolute error (ft) and the share within 3 ft.
"""

from __future__ import annotations

import argparse

import numpy as np

from playread.court import FT_TO_M, NBA
from playread.data import pbp, sportvu
from playread.data.games import resolve_game


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--game", required=True)
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args(argv)

    files = resolve_game(args.game, download=not args.no_download)
    trk = sportvu.game_frame(sportvu.read_game(files.tracking_json))
    ev = pbp.load_pbp(files.pbp_csv)
    ix = pbp._FrameIndex(trk, NBA)
    rx = NBA.half_length - NBA.rim_from_baseline
    pos = trk.set_index(["entity_id", "frame"])[["x", "y"]]

    fga = ev[ev["msg_type"].isin([pbp.MADE_FG, pbp.MISSED_FG])].copy()
    fga["pbp_ft"] = fga["desc"].str.extract(r"(\d+)'")[0].astype(float)
    measured = []
    for r in fga.to_dict("records"):
        f = pbp.event_frame(ix, r)
        key = (r["player_id"], int(f)) if not np.isnan(f) and r["player_id"] else None
        if key is None or key not in pos.index:
            measured.append(np.nan)
            continue
        x, y = pos.loc[key]
        measured.append(min(np.hypot(x - rx, y), np.hypot(x + rx, y)) / FT_TO_M)
    fga["tracking_ft"] = measured
    ok = fga.dropna(subset=["pbp_ft", "tracking_ft"])
    err = (ok["tracking_ft"] - ok["pbp_ft"]).abs()
    print(f"game {trk['game_id'].iloc[0]}: {len(fga)} FGA, {len(ok)} with a PBP distance")
    print(f"median |error| = {err.median():.1f} ft")
    print(f"within 3 ft    = {(err <= 3).mean():.1%}")
    print(f"off by > 8 ft  = {int((err > 8).sum())}")


if __name__ == "__main__":
    main()
