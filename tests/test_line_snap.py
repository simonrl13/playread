import numpy as np
import pytest

from tests import CV_SKIP

cv2 = pytest.importorskip("cv2", reason=CV_SKIP)

from playread.court.homography import landmarks, project  # noqa: E402
from playread.court.spec import FIBA  # noqa: E402
from playread.cv.line_snap import (  # noqa: E402
    SnapConfig,
    _four_point_H,
    court_curves,
    near_court_mask,
    paint_edges,
    snap_homography,
)

SIZE = (1280, 720)
WOOD, BLUE = (120, 170, 215), (200, 110, 40)  # BGR


def broadcast_H():
    court = np.float32([[-14, 7.5], [14, 7.5], [14, -7.5], [-14, -7.5]])
    img = np.float32([[150, 300], [1130, 300], [1700, 760], [-420, 760]])
    return cv2.getPerspectiveTransform(court, img)


def painted_floor(H):
    """Wood court with blue out-of-bounds band, keys + free-throw circles and center circle,
    like the g1 floor; a few white 'letters' inside a key."""
    w, h = SIZE
    img = np.full((h, w, 3), 60, np.uint8)  # stands

    def poly(court_pts, color):
        uv = project(H, np.asarray(court_pts, float)).round().astype(np.int32)
        cv2.fillPoly(img, [uv], color)

    L, W = FIBA.half_length, FIBA.half_width
    poly([[-L - 1.5, -W - 1.5], [L + 1.5, -W - 1.5], [L + 1.5, W + 1.5], [-L - 1.5, W + 1.5]], BLUE)
    poly([[-L, -W], [L, -W], [L, W], [-L, W]], WOOD)
    t = np.linspace(0, 2 * np.pi, 120)
    circle = np.c_[np.cos(t), np.sin(t)] * FIBA.ft_circle_radius
    poly(circle, BLUE)
    kw = FIBA.key_width / 2
    for s in (-1, 1):
        ft = s * (L - FIBA.key_length)
        poly([[s * L, -kw], [ft, -kw], [ft, kw], [s * L, kw]], BLUE)
        poly(circle + (ft, 0), BLUE)
    u, v = project(H, np.array([[L - 3.0, 0.0]]))[0].astype(int)
    cv2.putText(img, "CAIXA", (u - 40, v + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def test_court_curves_parts():
    allc = court_curves(FIBA, 0.5)
    some = court_curves(FIBA, 0.5, ("outline",))
    assert len(some) == 4 and len(allc) > len(some)
    with pytest.raises(ValueError):
        court_curves(FIBA, 0.5, ("no_such_line",))


def test_four_point_H_matches_opencv():
    src = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], float)
    dst = src + np.array([[3, -2], [1, 4], [-5, 2], [0.5, 0.5]])
    ref = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    assert np.allclose(_four_point_H(src, dst), ref / ref[2, 2], atol=1e-6)


def test_paint_edges_ignore_lettering_and_masked_boxes():
    H = broadcast_H()
    img = painted_floor(H)
    cfg = SnapConfig()
    ev = paint_edges(img, cfg)
    u, v = project(H, np.array([[FIBA.half_length - 3.0, 0.0]]))[0].astype(int)
    assert ev[v - 12 : v + 12, u - 40 : u + 40].sum() == 0  # lettering inside the key: no edges
    assert ev.sum() > 1000
    ev2 = paint_edges(img, cfg, mask_boxes=[(0, 0, 640, 720)])
    assert ev2[:, :640].sum() == 0 and ev2[:, 640:].sum() > 0


def test_snap_recovers_a_shifted_homography():
    H = broadcast_H()
    img = painted_floor(H)
    cfg = SnapConfig()
    # start 15 px right and 9 px down, slightly rescaled: a typical chained-tracker error
    G = np.array([[1.02, 0, 15.0 - 0.02 * 640], [0, 1.0, 9.0], [0, 0, 1]])
    H0 = G @ H
    ev = paint_edges(img, cfg, near_court=near_court_mask(H0, FIBA, img.shape, cfg.court_margin_m))
    res = snap_homography(H0, ev, FIBA, cfg)
    lm = landmarks(FIBA)
    pts = np.array([lm[n] for n in ("left_ft_far", "right_ft_near", "center", "mid_far")])
    before = np.linalg.norm(project(H0, pts) - project(H, pts), axis=1).max()
    after = np.linalg.norm(project(res.H, pts) - project(H, pts), axis=1).max()
    assert before > 10 and after < 2.5 and res.trusted and res.support > res.support_start
