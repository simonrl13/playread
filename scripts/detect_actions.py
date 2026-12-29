"""Milestone 3: the five action types on video possessions, and tuning on the tune split.

    # detections for the 30 drawn possessions (or --ids, or --all) -> parquet for tap_actions
    uv run --no-sync python scripts/detect_actions.py run --dir data/interim/cv/Yft3KKokLs4 \
        --game-id g1 --out data/interim/cv/Yft3KKokLs4/actions/pred.parquet
    # grid over a few thresholds, scored on the TUNE split only (never the test split)
    uv run --no-sync python scripts/detect_actions.py tune --dir data/interim/cv/Yft3KKokLs4 \
        --game-id g1

    # a multi-game set (scripts/tap_actions.py render-set): its manifest names the games
    uv run --no-sync python scripts/detect_actions.py run --set m3_fresh \
        --out data/interim/cv/m3_fresh/actions/pred.parquet

Thresholds: configs/actions.yaml. The test split is scored once with
`scripts/tap_actions.py score --split test` after the config is committed.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
from pathlib import Path

import pandas as pd

from playread.config import from_dict, load_yaml
from playread.cv.pipeline import get
from playread.labeling.store import LabelStore
from playread.labeling.taps import MODE, score_taps, split_rows
from playread.plays.actions import ActionConfig, detect_actions
from playread.tracking.video_views import possession_view

CONFIG = Path("configs/actions.yaml")


def manifest(game_id: str) -> dict:
    return json.loads((Path("data/labels") / game_id / "action_tap_manifest.json").read_text())


def views(d: Path, ids, game_id: str) -> dict:
    p = d / "possessions"
    poss = pd.read_parquet(p / "poss.parquet").set_index("possession_id", drop=False)
    rep = pd.read_parquet(p / "repaired.parquet")
    hold = pd.read_parquet(p / "holders.parquet")
    spec = get("FIBA")
    return {int(i): possession_view(rep, hold, poss.loc[i], spec, game_id) for i in ids}


def detect(vs: dict, cfg: ActionConfig) -> pd.DataFrame:
    out = []
    for pid, v in vs.items():
        if v is None:
            continue
        a = detect_actions(v, cfg)
        if len(a):
            out.append(a.assign(possession_id=pid))
    cols = ["possession_id", "type", "t", "frame", "player_id", "other_id"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


def cmd_run(a) -> None:
    cfg = from_dict(ActionConfig, load_yaml(a.config))
    if a.set:
        man = manifest(a.set)
        out = []
        for gid, g in man["games"].items():
            ids = [c["possession_id"] for c in man["clips"] if c["game_id"] == gid]
            out.append(detect(views(Path(g["dir"]), ids, gid), cfg).assign(game_id=gid))
        pred = pd.concat(out, ignore_index=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        pred.to_parquet(a.out, index=False)
        print(f"{len(pred)} actions in {len(man['clips'])} possessions -> {a.out}")
        return
    if a.all:
        ids = pd.read_parquet(a.dir / "possessions" / "poss.parquet")["possession_id"].tolist()
    elif a.ids:
        ids = [int(x) for x in a.ids.split(",")]
    else:
        ids = [c["possession_id"] for c in manifest(a.game_id)["clips"]]
    pred = detect(views(a.dir, ids, a.game_id), cfg)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(a.out, index=False)
    print(f"{len(pred)} actions in {len(ids)} possessions -> {a.out}")
    print(pred["type"].value_counts().to_string() if len(pred) else "")


def _set(d: dict, path: str, value) -> None:
    *head, last = path.split(".")
    for k in head:
        d = d.setdefault(k, {})
    d[last] = value


# A small grid: the few thresholds that CV noise moves away from the SportVU values
GRID = {
    "screens.screener.max_speed": [1.0, 2.0],
    "screens.screener.max_dist_to_screenee_defender": [1.5, 2.5],
    "screens.screenee.max_dist_to_screener": [2.5, 3.0],
    "cut.min_speed": [3.0, 3.5],
    "isolation.min_hold_s": [1.5, 2.5],
    "isolation.max_rim_m": [99.0, 9.0],
    "isolation.min_space_m": [4.0, 5.0],
}


def cmd_tune(a) -> None:
    man = manifest(a.game_id)
    taps = LabelStore(a.game_id).latest(MODE)
    ids = [c["possession_id"] for c in man["clips"] if c["split"] == "tune"]
    vs = views(a.dir, ids, a.game_id)
    base = load_yaml(a.config)
    keys = list(GRID)
    res = []
    for combo in itertools.product(*GRID.values()):
        y = copy.deepcopy(base)
        for k, val in zip(keys, combo, strict=True):
            _set(y, k, val)
        pred = detect(vs, from_dict(ActionConfig, y))
        rows, _ = split_rows(man["clips"], taps, pred, "tune")
        s = score_taps(rows, a.window)
        res.append(
            {
                **dict(zip(keys, combo, strict=True)),
                **{
                    f"{k}_f1": s[k]["f1"]
                    for k in ("screen", "pick_and_roll", "off_ball_screen", "cut", "all")
                },
                "all_tp": s["all"]["tp"],
                "all_det": s["all"]["detections"],
                "screen_tp": s["screen"]["tp"],
                "screen_det": s["screen"]["detections"],
                "cut_tp": s["cut"]["tp"],
                "cut_det": s["cut"]["detections"],
                "iso_tp": s["isolation"]["tp"],
                "iso_det": s["isolation"]["detections"],
            }
        )
    df = pd.DataFrame(res).sort_values("all_f1", ascending=False)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.report, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.head(a.top).to_string(index=False))
    print(f"{len(df)} settings, tune split only -> {a.report}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["run", "tune"])
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--set", help="multi-game set name (run)")
    ap.add_argument("--game-id", default="g1")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--ids")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--window", type=float, default=1.0)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--report", type=Path, default=Path("data/interim/actions_tune.csv"))
    a = ap.parse_args()
    {"run": cmd_run, "tune": cmd_tune}[a.cmd](a)


if __name__ == "__main__":
    main()
