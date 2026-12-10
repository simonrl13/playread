"""Score current possession types, defense-set timing, ball-screen detection and PnR
precision against the hand labels in data/labels/<game_id>/.

    uv run python scripts/eval_labels.py --game 01.01.2016.CHA.at.TOR
"""

from __future__ import annotations

import argparse

from playread.analysis import analyze_game
from playread.labeling.evaluate import evaluate_pnrs, evaluate_possessions
from playread.labeling.store import LabelStore


def _r(d: dict) -> dict:
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--game", required=True)
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args(argv)

    a = analyze_game(args.game, download=not args.no_download)
    store = LabelStore(a.game.game_id)
    print(f"# Label evaluation — game {a.game.game_id} (note the git commit in RESULTS.md)\n")
    pl = store.latest("possessions")
    if pl:
        e = evaluate_possessions(pl, a.possessions, a.screens)
        print(f"## Possession types (n = {e.n})\n")
        acc, wacc = e.accuracy, e.weighted_accuracy
        print(f"accuracy on sample {acc:.1%}, re-weighted to the game {wacc:.1%}")
        print("\nconfusion (rows = label, cols = prediction):\n")
        print(e.confusion.to_string())
        print("\n" + e.per_type.round(3).to_string())
        print(
            "\ndefense set:",
            {k: round(v, 3) if isinstance(v, float) else v for k, v in e.defense_set.items()},
        )
        print(
            "ball screens:",
            {k: round(v, 3) if isinstance(v, float) else v for k, v in e.screens.items()},
        )
    else:
        print("no possession labels yet")
    rl = store.latest("pnr")
    if rl:
        e = evaluate_pnrs(rl)
        print(f"\n## PnR (n = {e.n}, unclear {e.n_unclear})\n")
        print(f"precision (real PnRs among detected): {e.precision:.1%}")
        print("\ncoverage:\n" + e.coverage_counts.to_string())
        print("\noutcome:\n" + e.outcome_counts.to_string())
    else:
        print("no PnR labels yet")


if __name__ == "__main__":
    main()
