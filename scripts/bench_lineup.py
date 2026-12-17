"""Do player ids last a possession? Lineup joining (tracking/lineup.py) on simulated tracks.

    uv run --no-sync python scripts/bench_lineup.py --tracking \
        data/interim/0021500492_tracking.parquet --possessions data/interim/0021500492_poss.parquet

Clean NBA tracking is damaged by tracking/simulate.py (misses when players overlap, new ids,
swaps between close teammates), then stitched and joined. An "id jump" = a true player whose
id differs from the one they had in their previous sample. Synthetic, perfect team labels:
a check of the joining step, not an accuracy on video.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from playread.config import from_dict, load_yaml
from playread.tracking.lineup import LineupConfig, possession_lineups
from playread.tracking.simulate import SimConfig, simulate_tracker
from playread.tracking.stitch import StitchConfig, stitch


def id_jumps(rows: pd.DataFrame, col: str) -> int:
    """Changes of `col` along each true player's samples."""
    r = rows.sort_values(["truth", "t"])
    same = r["truth"] == r["truth"].shift()
    return int((same & (r[col] != r[col].shift())).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking", type=Path, required=True)
    ap.add_argument("--possessions", type=Path, required=True)
    ap.add_argument("--n", type=int, default=60, help="half-court possessions")
    ap.add_argument("--p-occluded", type=float, nargs="+", default=[0.3, 0.6, 0.8])
    ap.add_argument("--p-swap", type=float, default=0.02)
    a = ap.parse_args()
    cfg = from_dict(LineupConfig, load_yaml("possessions_video").get("lineup") or {})
    tf = pd.read_parquet(a.tracking)
    tf = tf[tf["entity_id"] != "ball"].dropna(subset=["x", "y"])
    poss = pd.read_parquet(a.possessions)
    poss = poss[poss["possession_type"] == "halfcourt"].head(a.n)
    out = []
    for p_occ in a.p_occluded:
        sim_cfg = replace(SimConfig(), p_miss_occluded=p_occ, p_swap=a.p_swap)
        tot = dict(samples=0, raw=0, stitched=0, joined=0, kept=0, n=0)
        for p in poss.itertuples():
            w = tf[tf["frame"].between(p.start_frame, p.end_frame)]
            if w["entity_id"].nunique() < 10:
                continue
            sim = simulate_tracker(w, sim_cfg, seed=int(p.start_frame)).assign(seg_id=0)
            st = stitch(sim, StitchConfig())
            st = st[st["stitched_id"].notna()]
            rows = st.rename(columns={"stitched_id": "entity_id", "team": "team_id"})
            one = pd.DataFrame([dict(possession_id=0, parts=[(w["t"].min(), w["t"].max())])])
            jn = possession_lineups(rows, one, cfg)
            tot["n"] += 1
            tot["samples"] += len(sim)
            tot["kept"] += len(jn)
            tot["raw"] += id_jumps(sim, "track_id")
            tot["stitched"] += id_jumps(st, "stitched_id")
            tot["joined"] += id_jumps(jn, "player")
        n = tot["n"]
        out.append(
            dict(
                p_occluded=p_occ,
                possessions=n,
                **{f"jumps_{k}": tot[k] / n for k in ("raw", "stitched", "joined")},
                rows_kept=tot["kept"] / tot["samples"],
            )
        )
    print(pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
