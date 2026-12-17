"""How jumpy are court positions? Used to compare two court mappings of the same detections.

Wobble = |p(t-1) - 2 p(t) + p(t+1)|, the change of step between neighbouring frames: zero for
smooth movement, so what is left is mapping noise, box noise and real acceleration. The last
two are the same for both mappings when they are compared on the same person-steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from playread.court.spec import CourtSpec
from playread.tracking.project import on_court


@dataclass(frozen=True)
class GateConfig:
    min_court_share: float = 0.95
    court_margin: float = 1.0
    max_speed: float = 10.0
    track_column: str = "trk_botsort"


def steps(dets: pd.DataFrame, frames: pd.DataFrame, cut_threshold: float, cfg: GateConfig):
    """Person-steps of three consecutive processed frames: `dets` (frame, cls, x, y, track id)
    -> index of the middle detection, `wobble` (m) and `speed` (m/s, the faster of the two
    steps). Tracks never cross a camera cut. Rows with an unmapped position are dropped."""
    order = pd.DataFrame(
        {
            "frame": frames["frame"].to_numpy(),
            "k": np.arange(len(frames)),
            "seg": np.cumsum(frames["cut"].to_numpy(float) > cut_threshold),
            "time": frames["t"].to_numpy(float),
        }
    )
    p = dets[(dets["cls"] == "player") & (dets[cfg.track_column] >= 0)]
    p = p[["frame", "x", "y", cfg.track_column]].rename(columns={cfg.track_column: "id"})
    p = p.reset_index().merge(order, on="frame").sort_values(["seg", "id", "k"])
    g = p.groupby(["seg", "id"])
    a, b = g.shift(1), g.shift(-1)
    ok = (a["k"] == p["k"] - 1) & (b["k"] == p["k"] + 1)
    d0 = p[["x", "y"]] - a[["x", "y"]]
    d1 = b[["x", "y"]] - p[["x", "y"]]
    v0 = np.hypot(d0["x"], d0["y"]) / (p["time"] - a["time"])
    v1 = np.hypot(d1["x"], d1["y"]) / (b["time"] - p["time"])
    out = pd.DataFrame(
        {
            "wobble": np.hypot(d1["x"] - d0["x"], d1["y"] - d0["y"]),
            "speed": np.maximum(v0, v1),
            "x": p["x"],
            "y": p["y"],
        }
    ).set_index(p["index"])
    return out[ok.to_numpy()].dropna()


def compare(old, new, spec: CourtSpec, cut_threshold: float, cfg: GateConfig) -> dict:
    """`old`, `new`: (frames, dets) of two mappings of the same detections -> metrics and the
    gate decision. Jumpiness is compared on the person-steps both mappings have, where at
    least one puts the player on the court."""
    s_old = steps(old[1], old[0], cut_threshold, cfg)
    s_new = steps(new[1], new[0], cut_threshold, cfg)
    both = s_old.index.intersection(s_new.index)
    on = on_court(s_old.loc[both, ["x", "y"]].to_numpy(), spec, cfg.court_margin)
    on |= on_court(s_new.loc[both, ["x", "y"]].to_numpy(), spec, cfg.court_margin)
    both = both[on]

    def stats(s):
        return {
            "wobble_median_m": float(s["wobble"].median()),
            "wobble_p95_m": float(s["wobble"].quantile(0.95)),
            "jump_share": float((s["speed"] > cfg.max_speed).mean()),
        }

    r = {"person_steps": len(both)}
    for name, (frames, _), s in (("old", old, s_old), ("new", new, s_new)):
        r[name] = {"court_share": float(frames["H"].notna().mean()), **stats(s.loc[both])}
    r["pass_court_share"] = r["new"]["court_share"] >= cfg.min_court_share
    r["pass_no_jumpier"] = all(
        r["new"][k] <= r["old"][k] for k in ("wobble_median_m", "wobble_p95_m", "jump_share")
    )
    r["pass"] = r["pass_court_share"] and r["pass_no_jumpier"]
    return r
