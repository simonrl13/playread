"""Tracking at screen moments (milestone 3 diagnosis), never on the spent test possessions.

    uv run --no-sync python scripts/screen_tracking.py --dir data/interim/cv/Yft3KKokLs4 \
        --game-id g1 [--possessions-dir possessions] [--out screen_tracking.json]

Moments: (a) Simon's screen taps on the 10 TUNE possessions (all five attackers);
(b) screen candidates (recall-first ball screens + the M3 screen detector) on half-court
possessions that were never tapped (the screen's two attackers, and all five);
(c) random moments in the same untapped possessions (all five), as a baseline.
The 20 test possessions of the first draw are excluded everywhere.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from playread.config import from_dict, load_yaml
from playread.cv.pipeline import get
from playread.labeling.store import LabelStore
from playread.labeling.taps import MODE, clip_to_video
from playread.plays.actions import ActionConfig, detect_actions
from playread.plays.candidates import CandidateConfig, screen_candidates
from playread.tracking.screen_diag import DiagConfig, moment_rows, summarize
from playread.tracking.video_views import possession_view

SEED = 20261229


def load(d: Path, sub: str):
    p = d / sub
    poss = pd.read_parquet(p / "poss.parquet")
    use = pd.read_parquet(p / "usable.parquet")[["possession_id", "half_court", "usable"]]
    poss = poss.merge(use, on="possession_id")
    tabs = {k: pd.read_parquet(p / f"{k}.parquet") for k in ("lineups", "repaired", "holders")}
    dets = pd.read_parquet(d / "full_kp3/cache/dets.parquet", columns=["frame", "cls", "x", "y"])
    fr = pd.read_parquet(d / "full_kp3/cache/frames.parquet", columns=["frame", "H"])
    H = {
        int(f): np.asarray(h, float).reshape(3, 3)
        for f, h in zip(fr["frame"], fr["H"], strict=True)
        if h is not None
    }
    return poss, tabs, dets[dets["cls"] != "ball"], H


def moments(a, poss, tabs) -> pd.DataFrame:
    man_path = Path("data/labels") / a.game_id / "action_tap_manifest.json"
    clips = json.loads(man_path.read_text())["clips"] if man_path.exists() else []
    drawn = {c["possession_id"] for c in clips}
    rows = []
    taps = LabelStore(a.game_id).latest(MODE) if clips else {}
    off = poss.set_index("possession_id")["offense"]
    for c in clips:
        if c["split"] != "tune" or c["key"] not in taps:
            continue  # never the test split
        for x in taps[c["key"]]["labels"]["taps"]:
            if x["type"] in ("pick_and_roll", "off_ball_screen"):
                rows.append(
                    {
                        "possession_id": c["possession_id"],
                        "t": clip_to_video(x["t"], c["segments"]),
                        "kind": "tap_screen_tune",
                        "offense": off[c["possession_id"]],
                    }
                )
    spec = get("FIBA")
    ccfg = from_dict(CandidateConfig, load_yaml("video_pnr")["candidates"])
    acfg = from_dict(ActionConfig, load_yaml("actions"))
    rng = np.random.default_rng(SEED)
    pool = poss[poss["half_court"] & ~poss["possession_id"].isin(drawn)]
    for p in pool.itertuples():
        v = possession_view(tabs["repaired"], tabs["holders"], pd.Series(p._asdict()), spec)
        if v is None or len(v.frames) < 10:
            continue
        found = []
        for r in screen_candidates(v, ccfg).itertuples():
            found.append((r.t, [r.screenee_id, r.screener_id]))
        acts = detect_actions(v, acfg)
        for r in acts[acts["type"].isin(["pick_and_roll", "off_ball_screen"])].itertuples():
            if all(abs(r.t - t) > 1.0 for t, _ in found):
                found.append((r.t, [r.player_id, r.other_id]))
        for t, pair in found:
            base = {"possession_id": p.possession_id, "t": t, "offense": p.offense}
            rows.append({**base, "kind": "candidate_pair", "slots": pair})
            rows.append({**base, "kind": "candidate_all5"})
        for t in rng.uniform(v.t[0] + 1, v.t[-1] - 1, size=2):
            rows.append(
                {
                    "possession_id": p.possession_id,
                    "t": t,
                    "kind": "random_all5",
                    "offense": p.offense,
                }
            )
    m = pd.DataFrame(rows)
    team = m["offense"].map({"team_light": "unifacisa", "team_dark": "opponent"})
    return m.assign(team=team)


def saved_moments(path: Path, poss: pd.DataFrame) -> pd.DataFrame:
    """The moments of an earlier run's rows (the pair's two slots for candidate_pair)."""
    r = pd.read_parquet(path)
    off = poss.set_index("possession_id")["offense"]
    out = []
    for (pid, t, kind), g in r.groupby(["possession_id", "t", "kind"]):
        row = {"possession_id": pid, "t": t, "kind": kind, "offense": off[pid]}
        if kind == "candidate_pair":
            row["slots"] = list(g["slot"])
        out.append(row)
    m = pd.DataFrame(out)
    return m.assign(team=m["offense"].map({"team_light": "unifacisa", "team_dark": "opponent"}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--game-id", default="g1")
    ap.add_argument("--possessions-dir", default="possessions")
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--moments-from",
        type=Path,
        help="rows parquet of an earlier run: re-check the SAME moments (before / after a fix)",
    )
    a = ap.parse_args()
    poss, tabs, dets, H = load(a.dir, a.possessions_dir)
    m = moments(a, poss, tabs) if a.moments_from is None else saved_moments(a.moments_from, poss)
    rows = moment_rows(m, tabs["lineups"], tabs["repaired"], dets, DiagConfig(), H)
    team = m.drop_duplicates(["possession_id"]).set_index("possession_id")["team"]
    rows["team"] = rows["possession_id"].map(team)
    res = {
        "all": summarize(rows),
        "unifacisa": summarize(rows[rows["team"] == "unifacisa"]),
    }
    out = a.out or a.dir / a.possessions_dir / "screen_tracking.json"
    out.write_text(json.dumps(res, indent=1))
    rows.to_parquet(out.with_suffix(".parquet"), index=False)
    print(pd.DataFrame(res["all"]).round(3).to_string())
    print("\nUnifacisa only")
    print(pd.DataFrame(res["unifacisa"]).round(3).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
