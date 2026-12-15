import numpy as np
import pandas as pd

from playread.tracking.mot_eval import mot_metrics
from playread.tracking.simulate import SimConfig, simulate_tracker
from playread.tracking.stitch import StitchConfig, stitch


def clean_two_players(seconds=6.0, hz=25.0):
    rows = []
    for k in range(int(seconds * hz)):
        t = k / hz
        rows.append(dict(frame=k, t=t, entity_id="p1", team_id="A", x=-5 + t, y=0.0))
        rows.append(dict(frame=k, t=t, entity_id="p2", team_id="B", x=5 - t, y=4.0))
    return pd.DataFrame(rows)


def as_gt(clean, frames):
    g = clean[clean["frame"].isin(frames)]
    return g.rename(columns={"entity_id": "id"})[["frame", "id", "x", "y"]]


def test_no_failures_reproduces_the_truth_at_10hz():
    clean = clean_two_players()
    cfg = SimConfig(p_miss_occluded=0, p_miss=0, noise_m=0, p_swap=0)
    sim = simulate_tracker(clean, cfg)
    assert sim["t"].nunique() == 60  # 6 s at 10 Hz
    assert sim["track_id"].nunique() == 2
    m = mot_metrics(
        as_gt(clean, set(sim["frame"])),
        sim.rename(columns={"track_id": "id"}),
        mode="dist",
        thr=0.5,
    )
    assert m["idf1"] == 1 and m["mota"] == 1


def test_misses_fragment_ids_and_stitching_repairs_them():
    clean = clean_two_players()
    cfg = SimConfig(p_miss_occluded=0, p_miss=0.15, noise_m=0.05, p_swap=0, new_id_after_frames=1)
    sim = simulate_tracker(clean, cfg, seed=3)
    assert sim["track_id"].nunique() > 2  # restarts after misses
    gt = as_gt(clean, set(sim["frame"]))
    before = mot_metrics(gt, sim.rename(columns={"track_id": "id"}), mode="dist", thr=0.5)
    st = stitch(sim.assign(seg_id=0), StitchConfig(min_tracklet_frames=1))
    after = mot_metrics(gt, st.rename(columns={"stitched_id": "id"}), mode="dist", thr=0.5)
    assert after["idf1"] > before["idf1"]
    assert st["stitched_id"].nunique() == 2


def test_seeded_and_deterministic():
    clean = clean_two_players()
    a = simulate_tracker(clean, SimConfig(p_miss=0.2), seed=1)
    b = simulate_tracker(clean, SimConfig(p_miss=0.2), seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert np.isfinite(a[["x", "y"]].to_numpy()).all()
