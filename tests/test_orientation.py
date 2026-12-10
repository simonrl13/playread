import numpy as np
import pandas as pd
import pytest

from playread.court import NBA
from playread.court.orientation import normalize_frame, normalize_xy, side_label


def test_attacking_left_basket_is_rotated_to_right():
    x, y = normalize_xy(*NBA.rim(-1), attack_side=-1)
    assert (x, y) == pytest.approx(NBA.rim(1))


def test_attacking_right_is_unchanged():
    x, y = normalize_xy([3.0, -2.0], [1.0, 4.0], attack_side=1)
    assert x == pytest.approx([3.0, -2.0]) and y == pytest.approx([1.0, 4.0])


def test_rotation_preserves_offense_left():
    # Offense attacks the left basket (x < 0), so it faces -x and its left hand is -y.
    # A player in the offense's left corner stands at y < 0 in raw coords ...
    rx, _ = NBA.rim(-1)
    x, y = normalize_xy(rx + 0.5, -6.5, attack_side=-1)
    # ... and must end up on the offense's left (+y) after normalization, near the +x rim.
    assert x > 0
    assert side_label(y, 2.45) == "left"


def _cross(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def test_rotation_is_not_a_mirror():
    # Mirror would keep y; rotation flips it. Distances and handedness preserved.
    pts = np.array([[1.0, 2.0], [4.0, -1.0], [-3.0, 0.5]])
    x, y = normalize_xy(pts[:, 0], pts[:, 1], -1)
    cross_before = _cross(pts[1] - pts[0], pts[2] - pts[0])
    after = np.c_[x, y]
    cross_after = _cross(after[1] - after[0], after[2] - after[0])
    assert np.sign(cross_before) == np.sign(cross_after)


def test_per_row_attack_side():
    x, y = normalize_xy([1.0, 1.0], [2.0, 2.0], [1, -1])
    assert x == pytest.approx([1.0, -1.0]) and y == pytest.approx([2.0, -2.0])


def test_invalid_attack_side():
    with pytest.raises(ValueError):
        normalize_xy(1.0, 1.0, 0)


def test_side_labels():
    assert list(side_label([3.0, 0.0, -3.0], 2.45)) == ["left", "middle", "right"]
    assert side_label(0.1, 2.45) == "middle"


def test_normalize_frame_copies():
    df = pd.DataFrame({"x": [1.0], "y": [2.0]})
    out = normalize_frame(df, -1)
    assert out.loc[0, "x"] == -1.0 and df.loc[0, "x"] == 1.0
