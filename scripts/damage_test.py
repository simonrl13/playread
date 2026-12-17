"""How good must tracking be for the play detectors? Damaged SportVU (tracking/damage.py).

    uv run --no-sync python scripts/damage_test.py --out data/interim/eval/damage

Half-court possessions of clean NBA tracking: ball screens found on the clean data are the
reference; then each failure is added and the detectors run again, unchanged. Reports recall
and precision against the clean detections (same time +- match_tol_s; "roles": also the same
two attackers) for the strict rules and the recall-first candidate rules. Not an accuracy on
video. Settings: configs/damage_test.yaml.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from playread.analysis import analyze_game
from playread.config import from_dict, load_config, load_yaml
from playread.court import NBA
from playread.plays.candidates import CandidateConfig, screen_candidates
from playread.plays.screens import ScreenConfig, detect_screens
from playread.plays.view import build_view
from playread.tracking.damage import Damage, damage_possession, holder_ball, match_events
from playread.tracking.repair import RepairConfig

ROLES = ("screenee_id", "screener_id")


def detect(rows, p, scfg, ccfg):
    kw = dict(
        offense_team=p.offense_team_id,
        defense_team=p.defense_team_id,
        start_frame=p.start_frame,
        end_frame=p.end_frame,
        attack_side=p.attack_side,
        spec=NBA,
        min_presence=0.3,
    )
    v = build_view(rows, **kw)
    s = detect_screens(v, scfg)
    return {"strict": s[s["on_ball"].astype(bool)], "candidates": screen_candidates(v, ccfg)}


def run_game(game: str, cfg: dict) -> tuple[int, dict]:
    """-> (half-court possessions, {(damage, rules): [reference, found, matched, same roles]})"""
    scfg = load_config(ScreenConfig, "screens")
    ccfg = from_dict(CandidateConfig, load_yaml("video_pnr")["candidates"])
    cases = {"clean, ball on holder": Damage()}
    for k, vals in cfg["sweeps"].items():
        cases |= {f"{k} {v}": Damage(**{k: v}) for v in vals}
    cases |= {k: Damage(**v) for k, v in cfg["combined"].items()}
    fix = from_dict(RepairConfig, cfg["repair"])
    runs = [(f"{n}{' + repair' if r else ''}", d, r) for n, d in cases.items() for r in (None, fix)]
    tot, n_poss = {}, 0
    g = analyze_game(game, download=False)
    poss = g.possessions[g.possessions["possession_type"] == "halfcourt"]
    tr = g.tracking.sort_values("frame", kind="stable")
    fr = tr["frame"].to_numpy()
    for p in poss.itertuples():
        rows = tr.iloc[
            np.searchsorted(fr, p.start_frame) : np.searchsorted(fr, p.end_frame, "right")
        ]
        if rows.empty:
            continue
        n_poss += 1
        ref = detect(rows, p, scfg, ccfg)
        held = holder_ball(rows)
        for name, d, rep in runs:
            for seed in cfg["seeds"]:
                rng = np.random.default_rng([seed, int(p.start_frame)])
                got = detect(damage_possession(held, d, rng, rep), p, scfg, ccfg)
                for rule in ref:
                    t = tot.setdefault((name, rule), np.zeros(4))
                    t += [
                        len(ref[rule]),
                        len(got[rule]),
                        match_events(ref[rule], got[rule], cfg["match_tol_s"]),
                        match_events(ref[rule], got[rule], cfg["match_tol_s"], ROLES),
                    ]
    print("done", game, flush=True)
    return n_poss, tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="damage_test")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    tot, n_poss = {}, 0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for n, t in pool.map(run_game, cfg["games"], [cfg] * len(cfg["games"])):
            n_poss += n
            for k, v in t.items():
                tot[k] = tot.get(k, 0) + v
    out = pd.DataFrame(
        [
            dict(
                damage=n,
                rules=r,
                reference=int(v[0]),
                recall=v[2] / v[0],
                precision=v[2] / max(v[1], 1),
                recall_same_players=v[3] / v[0],
            )
            for (n, r), v in tot.items()
        ]
    )
    a.out.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out / "damage.csv", index=False)
    (a.out / "config.json").write_text(json.dumps(cfg | {"possessions": n_poss}, indent=1))
    print(n_poss, "half-court possessions")
    print(out.round(2).to_string())


if __name__ == "__main__":
    main()
