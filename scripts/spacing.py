"""Spacing of the five attackers per team for one tracked game: numbers, chart and a clip.

    uv run python scripts/spacing.py --track-dir data/interim/cv/<id>/full_kp3/botsort_stitch \
        --runs data/interim/cv/<id>/clock/runs.csv --names team_light=Unifacisa \
        team_dark=Brasília --clip-frames 191985 192108 --out data/interim/eval/spacing_g1

Writes spacing.json, attacks.csv, spacing.png and (with --clip-frames) spacing.gif.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from playread.config import load_config
from playread.court.spec import get_spec
from playread.cv.scoreboard import clock_at
from playread.plays.spacing import (
    SpacingConfig,
    attack_table,
    per_attack,
    spacing_frames,
    team_summary,
)
from playread.report.spacing_view import spacing_chart, spacing_clip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track-dir", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True, help="game clock runs.csv")
    ap.add_argument("--names", nargs=2, required=True, help="team_id=Name, chart order")
    ap.add_argument("--clip-frames", type=int, nargs=2, help="first and last video frame")
    ap.add_argument("--clip-speed", type=float, default=0.5)
    ap.add_argument("--title", default="Spacing in settled half-court attacks")
    ap.add_argument("--note", default="", help="second footer line of the chart (known error)")
    ap.add_argument("--spec", default="FIBA")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg, names = load_config(SpacingConfig, "spacing"), dict(n.split("=") for n in a.names)
    runs = pd.read_csv(a.runs)
    tf = pd.read_parquet(a.track_dir / "tracking.parquet")
    tf["period"], tf["game_clock"] = clock_at(tf["t"].to_numpy(float), runs)
    hold = pd.read_parquet(a.track_dir / "ball_holder.parquet")
    hold["team_id"] = hold["holder"].map(
        tf.drop_duplicates("entity_id").set_index("entity_id")["team_id"]
    )
    step = float(tf.drop_duplicates("frame").sort_values("frame")["t"].diff().median())
    direction = attack_table(tf, hold)
    moments = spacing_frames(tf, direction, cfg)
    attacks = per_attack(moments, step, cfg)
    summary = team_summary(attacks)
    a.out.mkdir(parents=True, exist_ok=True)
    attacks.to_csv(a.out / "attacks.csv", index=False)
    r = {
        "direction_agreement": float(direction["agreement"].iloc[0]),
        "tracked_seconds": float(tf["frame"].nunique() * step),
        "teams": summary.assign(name=summary["team_id"].map(names)).to_dict("records"),
    }
    (a.out / "spacing.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps(r, indent=1))
    spacing_chart(
        attacks,
        summary,
        names,
        a.out / "spacing.png",
        title=a.title,
        subtitle="One dot = one attack. Black: team median with its 95% interval.",
        footer=f"Measured from one broadcast video: {summary['seconds'].sum():.0f} s of half-court "
        f"play in which exactly five players per team were tracked.\n{a.note}",
    )
    if a.clip_frames:
        m = moments[moments["frame"].between(*a.clip_frames)]
        if m["offense"].nunique() != 1 or np.ptp(m["frame"].diff().dropna()) > 0:
            raise SystemExit("the clip must be one attack without missing moments")
        off = m["offense"].iloc[0]
        other = next(n for t, n in names.items() if t != off)
        spacing_clip(
            tf,
            m,
            get_spec(a.spec),
            a.out / "spacing.gif",
            offense=off,
            title=f"{names[off]} attack, from broadcast video to the floor",
            fps=a.clip_speed / step,
            names=(names[off], other),
            footer=f"playread: positions computed from video, shown at {a.clip_speed:g}x speed",
        )


if __name__ == "__main__":
    main()
