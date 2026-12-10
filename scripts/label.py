"""Hand-label possessions and PnRs in the browser (local only).

    uv run python scripts/label.py --game 01.01.2016.CHA.at.TOR
    uv run python scripts/label.py --game 01.01.2016.CHA.at.TOR --mode pnr --n 100

Opens a server on 127.0.0.1 and prints a URL with a one-time session token. Labels are
appended to data/labels/<game_id>/{possessions,pnr}.jsonl (gitignored). Predictions are
hidden while labelling; score them with scripts/eval_labels.py.
"""

from __future__ import annotations

import argparse

from playread.analysis import analyze_game
from playread.court import NBA
from playread.labeling.items import pnr_queue, possession_queue
from playread.labeling.server import LabelApp, serve
from playread.labeling.store import LabelStore


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--game", required=True)
    ap.add_argument("--mode", choices=("both", "possessions", "pnr"), default="both")
    ap.add_argument("--n", type=int, default=100, help="items per mode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--labeler", default="me")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args(argv)

    a = analyze_game(args.game, download=not args.no_download)
    queues = {}
    if args.mode in ("both", "possessions"):
        queues["possessions"] = possession_queue(a.possessions, a.screens, args.n, args.seed)
    if args.mode in ("both", "pnr"):
        queues["pnr"] = pnr_queue(a.possessions, a.pnrs, args.n, args.seed)
    app = LabelApp(
        tracking=a.tracking,
        possessions=a.possessions,
        spec=NBA,
        teams={t: v["abbreviation"] for t, v in a.game.teams.items()},
        names={p: v["name"] for p, v in a.game.players.items()},
        queues=queues,
        store=LabelStore(a.game.game_id),
        labeler=args.labeler,
    )
    serve(app, args.port)


if __name__ == "__main__":
    main()
