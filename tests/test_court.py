import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from playread.court import FIBA, FT_TO_M, NBA, draw_court, get_spec  # noqa: E402


def test_fiba_dimensions():
    assert (FIBA.length, FIBA.width) == (28.0, 15.0)
    assert FIBA.rim(1) == pytest.approx((14.0 - 1.575, 0.0))
    assert FIBA.rim(-1) == pytest.approx((-(14.0 - 1.575), 0.0))
    # FIBA rulebook: corner three lines are 2.99 m long from the baseline.
    assert FIBA.three_pt_corner_depth == pytest.approx(2.99, abs=0.01)


def test_nba_converted_to_meters():
    assert NBA.length == pytest.approx(28.6512)
    assert NBA.width == pytest.approx(15.24)
    assert NBA.three_pt_radius == pytest.approx(7.239, abs=1e-3)
    # NBA corner three is ~14 ft from the baseline.
    assert NBA.three_pt_corner_depth / FT_TO_M == pytest.approx(14.2, abs=0.1)


def test_corner_line_meets_arc():
    for spec in (FIBA, NBA):
        rx, _ = spec.rim(-1)
        x = -spec.half_length + spec.three_pt_corner_depth
        assert math.hypot(x - rx, spec.three_pt_corner) == pytest.approx(spec.three_pt_radius)


def test_get_spec_nbb_is_fiba():
    assert get_spec("nbb") is FIBA
    with pytest.raises(ValueError):
        get_spec("wnba")


def test_rim_side_validation():
    with pytest.raises(ValueError):
        FIBA.rim(0)


def test_draw_court_sets_limits():
    fig, ax = plt.subplots()
    draw_court(ax, FIBA, margin=1.0)
    assert ax.get_xlim() == pytest.approx((-15.0, 15.0))
    assert ax.get_ylim() == pytest.approx((-8.5, 8.5))
    plt.close(fig)
