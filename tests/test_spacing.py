import numpy as np
import pandas as pd
import pytest

from playread.plays.spacing import (
    SpacingConfig,
    attack_table,
    per_attack,
    spacing_frames,
    spacing_metrics,
    team_summary,
)

SQUARE = np.array([[0, 0], [4, 0], [4, 4], [0, 4], [2, 2]], float)


def test_metrics_on_a_square_with_one_in_the_middle():
    m = spacing_metrics(SQUARE)
    s = np.sqrt(8)
    assert m["area"] == pytest.approx(16)
    assert m["spacing"] == pytest.approx((4 * 4 + 2 * 2 * s + 4 * s) / 10)
    assert m["nearest"] == pytest.approx(s) and m["closest_pair"] == pytest.approx(s)
    assert spacing_metrics(np.c_[np.arange(5.0), np.zeros(5)])["area"] == 0


def game(scale_b=1.0, drop=None):
    """A attacks +x in period 1 (t 0-10), then B attacks -x (20-30); sides swap in period 3."""
    rows = []
    for t0, period, off, side in ((0, 1, "A", 1), (20, 1, "B", -1), (40, 3, "A", -1)):
        for k in range(101):
            t = t0 + k / 10
            for team in "AB":
                scale = scale_b if team == "B" else 1.0
                shape = SQUARE * scale if team == off else SQUARE * 0.5
                for j, (x, y) in enumerate(shape + [3, -2]):
                    if drop == (team, j) and t0 == 0 and k < 60:
                        continue
                    rows.append((round(t * 10), t, period, f"{team}{j}", team, side * x, y))
    cols = ["frame", "t", "period", "entity_id", "team_id", "x", "y"]
    return pd.DataFrame(rows, columns=cols)


def holders(tf):
    off = tf.drop_duplicates("frame")[["frame", "t"]]
    return off.assign(team_id=np.where((off["t"] >= 20) & (off["t"] < 40), "B", "A"))


def test_direction_is_found_and_swaps_at_half_time():
    tf = game()
    a = attack_table(tf, holders(tf)).set_index(["team_id", "half"])["side"]
    assert a.to_dict() == {("A", 1): 1, ("A", 2): -1, ("B", 1): -1, ("B", 2): 1}


def test_spacing_per_attack_and_team():
    cfg, tf = SpacingConfig(), game(scale_b=1.5)
    f = spacing_frames(tf, attack_table(tf, holders(tf)), cfg)
    assert f["t"].min() == pytest.approx(3.0)  # the first 3 s are skipped
    att = per_attack(f, 0.1, cfg)
    assert att["offense"].tolist() == ["A", "B", "A"]
    s = team_summary(att).set_index("team_id")
    assert s.loc["B", "spacing"] == pytest.approx(1.5 * s.loc["A", "spacing"])
    assert s.loc["A", "attacks"] == 2 and s.loc["A", "area"] == pytest.approx(16)


def test_moments_without_five_against_five_are_not_used():
    cfg, tf = SpacingConfig(), game(drop=("B", 2))
    f = spacing_frames(tf, attack_table(tf, holders(tf)), cfg)
    assert f["t"].min() == pytest.approx(6.0)


def test_chart_and_clip_are_written(tmp_path):
    from playread.court.spec import FIBA
    from playread.report.spacing_view import spacing_chart, spacing_clip

    cfg, tf = SpacingConfig(), game(scale_b=1.5)
    f = spacing_frames(tf, attack_table(tf, holders(tf)), cfg)
    att = per_attack(f, 0.1, cfg)
    text = dict(title="t", subtitle="s", footer="f")
    png = spacing_chart(att, team_summary(att), {"A": "A", "B": "B"}, tmp_path / "c.png", **text)
    clip = spacing_clip(
        tf, f.iloc[:4], FIBA, tmp_path / "c.gif", offense="A", title="t", fps=5, names=("A", "B")
    )
    assert png.stat().st_size > 0 and clip.stat().st_size > 0
