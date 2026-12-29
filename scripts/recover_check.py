"""How right is the gap recovery (tracking/recover.py)? Hide some of the lineup's own boxes,
recover, count how many come back to the right player. Never on the spent test possessions.

    uv run --no-sync python scripts/recover_check.py --dir data/interim/cv/Yft3KKokLs4 \
        --game-id g1 --possessions-dir possessions_prerecover

--possessions-dir must hold a build WITHOUT recovery (its lineups are the input).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from playread.config import from_dict, load_yaml
from playread.tracking.recover import RecoverConfig, masked_check

SEEDS = (0, 1, 2)


def spent_test_ids(game_id: str) -> set[int]:
    p = Path("data/labels") / game_id / "action_tap_manifest.json"
    if not p.exists():
        return set()
    return {c["possession_id"] for c in json.loads(p.read_text())["clips"] if c["split"] == "test"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--game-id", default="g1")
    ap.add_argument("--possessions-dir", default="possessions_prerecover")
    ap.add_argument("--share", type=float, default=0.1)
    a = ap.parse_args()
    p = a.dir / a.possessions_dir
    poss = pd.read_parquet(p / "poss.parquet")
    poss["parts"] = [json.loads(x) if isinstance(x, str) else x for x in poss["parts"]]
    lu = pd.read_parquet(p / "lineups.parquet")
    if "recovered" in lu and lu["recovered"].any():
        raise SystemExit("these lineups already contain recovered rows: use a build without")
    lu = lu[~lu["possession_id"].isin(spent_test_ids(a.game_id))]
    dets = pd.read_parquet(a.dir / "full_kp3/cache/dets.parquet")
    boxes = dets.loc[dets["cls"] == "player", ["frame", "x", "y", "x0", "y0", "x1", "y1"]]
    frames = pd.read_parquet(a.dir / "full_kp3/cache/frames.parquet", columns=["frame", "t"])
    cfg = from_dict(RecoverConfig, load_yaml("possessions_video")["recover"])
    rows = [masked_check(lu, boxes, poss, frames, cfg, share=a.share, seed=s) for s in SEEDS]
    df = pd.DataFrame(rows, index=[f"seed {s}" for s in SEEDS])
    print(df.round(4).to_string())
    print("mean:", df.mean().round(4).to_dict())


if __name__ == "__main__":
    main()
