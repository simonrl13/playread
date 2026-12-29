"""Possessions, player ids and ball holder for one broadcast game, and the gate count.

    # 1. shot clock and scores from the saved scorebug crops
    uv run --no-sync python scripts/video_possessions.py read --dir data/interim/cv/<id> \
        --templates data/interim/cv/clock/bug_templates.npz
    # 2. possessions -> ids -> ball holder -> which possessions are usable
    uv run --no-sync python scripts/video_possessions.py build --dir data/interim/cv/<id> \
        --balls data/interim/cv/<id>/ball/det_r1.parquet

Needs, in --dir: full_kp3 (scripts/cv_track.py), clock/runs.csv (game_clock.py),
clock/bug_crops.npz (bug_crops.py), appearance/ (appearance_pass.py) and the ball candidates
(ball_pass.py). Writes possessions/ : possessions, events, lineups, repaired, holders,
usable (parquet) and summary.json.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from playread.config import from_dict, load_config, load_yaml
from playread.court.spec import FIBA
from playread.cv.pipeline import BaselineConfig
from playread.cv.possessions import (
    VideoPossessionConfig,
    build_possessions,
    gate_summary,
    read_scorebug,
    track_possessions,
)
from playread.cv.run import SegmentConfig, TrackRunConfig, assemble_players, segment_table
from playread.cv.scoreboard import clock_at
from playread.plays.spacing import attack_table

SCORE_TEAMS = {"score_left_c": "team_light", "score_right_c": "team_dark"}


def cmd_read(a) -> None:
    z, tp = np.load(a.dir / "clock/bug_crops.npz"), np.load(a.templates)
    r = read_scorebug({k: z[k] for k in z.files}, {k: tp[k] for k in tp.files})
    r.to_parquet(a.dir / "clock/bug_reads.parquet")
    last = r[["score_left_c", "score_right_c"]].iloc[-1].astype(int).tolist()
    print(f"{len(r)} samples, shot clock unreadable {r['shot'].isna().mean():.1%}, final {last}")


def load_players(run: Path, jersey_dir: Path, cfg: VideoPossessionConfig):
    """-> (players with track ids and teams, all processed frames, boxes of all people)."""
    cache = run / "cache"
    frames = pd.read_parquet(cache / "frames.parquet")
    dets = pd.read_parquet(cache / "dets.parquet")
    cols = ["row", "visible", "white", "black", "red"]
    jersey = pd.concat([pd.read_parquet(p, columns=cols) for p in sorted(jersey_dir.glob("*"))])
    jersey = jersey.drop_duplicates("row").set_index("row")
    overlays = BaselineConfig.load().camera.ignore_boxes
    rcfg = TrackRunConfig(
        overlays=tuple(tuple(b) for b in overlays),
        segments=from_dict(SegmentConfig, load_yaml("cv_track")["segments"]),
        team_split_window=cfg.team_split_window,
    )
    sb, th = np.load(cache / "scoreboard.npy"), np.load(cache / "thumbs.npy")
    seg, segs = segment_table(frames, sb, th, rcfg)
    q = assemble_players(
        frames,
        dets,
        seg,
        segs,
        "botsort",
        FIBA,
        rcfg,
        do_stitch=True,
        jersey=jersey,
        feet_only=cfg.feet_only,
        foot_raise=cfg.foot_raise,
    )
    people = dets.loc[dets["cls"] != "ball", ["frame", "x0", "y0", "x1", "y1"]]
    boxes = dets.loc[dets["cls"] == "player", ["frame", "x", "y", "x0", "y0", "x1", "y1"]]
    return q, frames[["frame", "t"]], people, boxes


def cmd_build(a) -> None:
    cfg = load_config(VideoPossessionConfig, "possessions_video")
    base = a.dir / "full_kp3/botsort_stitch"
    tf, h = (pd.read_parquet(base / f"{n}.parquet") for n in ("tracking", "ball_holder"))
    runs = pd.read_csv(a.dir / "clock/runs.csv")
    reads = pd.read_parquet(a.dir / "clock/bug_reads.parquet")
    tf["period"], tf["game_clock"] = clock_at(tf["t"].to_numpy(float), runs)
    team_of = tf.drop_duplicates("entity_id").set_index("entity_id")["team_id"]
    attacks = attack_table(tf, h.assign(team_id=h["holder"].map(team_of)))
    poss, events = build_possessions(reads, tf, runs, attacks, SCORE_TEAMS, cfg.clock)
    players, frames, people, boxes = load_players(a.dir / "full_kp3", a.dir / "appearance", cfg)
    balls = pd.read_parquet(a.balls)
    res = track_possessions(players, balls, poss, frames, people, cfg, boxes)

    out = a.dir / "possessions"
    out.mkdir(exist_ok=True)
    poss.assign(parts=[json.dumps(p) for p in poss["parts"]]).to_parquet(out / "poss.parquet")
    events.to_parquet(out / "events.parquet")
    for k, d in res.items():
        d.to_parquet(out / f"{k}.parquet")
    gate = gate_summary(res["usable"])
    print(gate.round(2).to_string())
    # how much the count depends on the limits (the gate itself keeps the agreed ones)
    u, rows = res["usable"], []
    for known in (0.8, 0.65, 0.5):
        if known != cfg.ball.known_p:
            c = replace(cfg, ball=replace(cfg.ball, known_p=known))
            u = track_possessions(players, balls, poss, frames, people, c, boxes)["usable"]
        g = u[u["half_court"]]
        for share in (0.8, 0.7, 0.6):
            ok = (g["attackers_ok"] >= share) & (g["ball_ok"] >= share)
            rows.append(
                {"known_p": known, "share": share} | ok.groupby(g["offense"]).sum().to_dict()
            )
    sens = pd.DataFrame(rows)
    print(sens.to_string(index=False))
    live = res["holders"]["state"].value_counts(normalize=True)
    summary = dict(
        possessions=poss.groupby("offense").size().to_dict(),
        points=poss.groupby("offense")["points"].sum().to_dict(),
        per_period=[
            dict(period=int(p), offense=o, n=int(n))
            for (p, o), n in poss.groupby(["period", "offense"]).size().items()
        ],
        # the scorebug's own total (sum of its score changes) and what no possession took:
        # points scored in clock stretches that were never read, or free throws in a long stop
        scorebug_points=events.groupby("team")["points"].sum().to_dict(),
        unattached_points=events[events["possession_id"].isna()]
        .groupby("team")["points"]
        .sum()
        .to_dict(),
        score_changes=len(events),
        score_direct=int(events["direct"].sum()),
        gate=json.loads(gate.to_json(orient="index")),
        sensitivity=sens.to_dict("records"),
        ball_state=live.round(3).to_dict(),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=int))
    keys = ("possessions", "points", "scorebug_points", "unattached_points", "score_direct")
    print({k: summary[k] for k in (*keys, "ball_state")})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["read", "build"])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument(
        "--templates", type=Path, default=Path("data/interim/cv/clock/bug_templates.npz")
    )
    ap.add_argument("--balls", type=Path)
    a = ap.parse_args()
    {"read": cmd_read, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
