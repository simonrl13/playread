import numpy as np
import pytest

from tests import CV_SKIP

cv2 = pytest.importorskip("cv2", reason=CV_SKIP)
pytest.importorskip("supervision", reason=CV_SKIP)  # cv.datasets imports cv.detector

from playread.court.homography import project  # noqa: E402
from playread.court.keypoints import (  # noqa: E402
    NOT_FITTED,
    ROBOFLOW_COURT_33,
    court_error_m,
    fit_keypoint_homography,
    image_to_court,
    keypoint_court_positions,
    smooth_homographies,
)
from playread.court.spec import FIBA, NBA  # noqa: E402
from playread.cv.datasets import read_yolo_pose_labels  # noqa: E402

# flip_idx of basketball-court-detection-2 v22 (data.yaml)
FLIP_IDX = [27, 28, 29, 30, 31, 32, 26, 24, 25, 21, 22, 23, 18, 19, 20, 15, 16, 17, 12, 13, 14]
FLIP_IDX += [9, 10, 11, 7, 8, 6, 0, 1, 2, 3, 4, 5]


def camera_H(spec=FIBA, img=(1280, 720)) -> np.ndarray:
    """A plausible broadcast view: court -> image, near sideline at the bottom of the frame."""
    L, W = spec.half_length, spec.half_width
    court = np.array([[-L, -W], [L, -W], [L, W], [-L, W]], float)
    w, h = img
    image = np.array([[-0.25 * w, 0.95 * h], [1.25 * w, 0.95 * h], [0.85 * w, 0.2 * h]])
    image = np.vstack([image, [[0.15 * w, 0.2 * h]]])
    return cv2.getPerspectiveTransform(court.astype(np.float32), image.astype(np.float32))


def visible_kpts(H, spec=FIBA, img=(1280, 720)) -> np.ndarray:
    """Image positions of every fitted keypoint inside the frame, NaN otherwise."""
    court = keypoint_court_positions(spec)
    k = np.full((33, 2), np.nan)
    ok = np.isfinite(court).all(1)
    k[ok] = project(H, court[ok])
    inside = (k[:, 0] >= 0) & (k[:, 0] < img[0]) & (k[:, 1] >= 0) & (k[:, 1] < img[1])
    k[~inside] = np.nan
    return k


def test_layout_has_33_points_and_is_mirror_consistent():
    assert len(ROBOFLOW_COURT_33) == 33
    for i, j in enumerate(FLIP_IDX):
        a, b = ROBOFLOW_COURT_33[i], ROBOFLOW_COURT_33[j]
        swapped = a.replace("left", "@").replace("right", "left").replace("@", "right")
        assert swapped == b, (i, a, b)


def test_positions_follow_the_spec():
    nba, fiba = keypoint_court_positions(NBA), keypoint_court_positions(FIBA)
    assert fiba[0] == pytest.approx([-14.0, 7.5])  # left_corner_far
    assert fiba[16] == pytest.approx([0.0, 0.0])
    # 3-pt line joins and top differ between FIBA and NBA
    assert fiba[7, 0] == pytest.approx(-(14 - FIBA.three_pt_corner_depth))
    assert abs(fiba[7, 0] - nba[7, 0]) > 0.9
    assert fiba[13, 0] == pytest.approx(-(14 - 1.575 - 6.75))
    # rims and sideline points are never fitted
    for i, n in enumerate(ROBOFLOW_COURT_33):
        assert np.isnan(fiba[i]).all() == (n in NOT_FITTED)


def test_fit_recovers_the_camera():
    H = camera_H()
    k = visible_kpts(H)
    fh = fit_keypoint_homography(k, FIBA)
    assert fh.H is not None and fh.n_inliers == fh.n_points >= 10
    assert fh.rmse_px < 1e-3
    err = court_error_m(fh.H, k, FIBA)
    assert len(err) == fh.n_points and err.max() < 1e-4


def test_fit_rejects_outliers_and_low_confidence():
    H = camera_H()
    k = visible_kpts(H)
    seen = np.flatnonzero(np.isfinite(k).all(1))
    bad = k.copy()
    bad[seen[:2]] += [150.0, -90.0]  # two badly placed points
    fh = fit_keypoint_homography(bad, FIBA, ransac_px=5.0)
    assert fh.n_inliers == len(seen) - 2
    assert court_error_m(fh.H, k, FIBA).max() < 0.01
    # the same points excluded by confidence instead
    conf = np.ones(33)
    conf[seen[:2]] = 0.1
    fh2 = fit_keypoint_homography(bad, FIBA, conf=conf, min_conf=0.5)
    assert fh2.n_points == len(seen) - 2


def test_fit_fails_on_too_few_or_collinear_points():
    H = camera_H()
    k = visible_kpts(H)
    only_baseline = np.full_like(k, np.nan)
    for i in (0, 1, 2, 3, 4, 5):  # left baseline: all on one line
        only_baseline[i] = project(H, keypoint_court_positions(FIBA)[i : i + 1])[0]
    assert fit_keypoint_homography(only_baseline, FIBA).H is None
    three = np.full_like(k, np.nan)
    three[[9, 10, 11]] = k[[9, 10, 11]]
    assert fit_keypoint_homography(three, FIBA).H is None


def test_court_error_in_meters_for_a_shifted_homography():
    H = camera_H()
    k = visible_kpts(H)
    shift = np.array([[1, 0, 0.5], [0, 1, 0], [0, 0, 1]], float)  # court moved 0.5 m along x
    err = court_error_m(H @ shift, k, FIBA)
    assert err == pytest.approx(np.full(len(err), 0.5), abs=1e-6)
    p = image_to_court(H, project(H, np.array([[3.0, -2.0]])))
    assert p[0] == pytest.approx([3.0, -2.0])


def test_smoothing_reduces_jitter_and_respects_cuts():
    rng = np.random.default_rng(0)
    img = (1280, 720)
    H = camera_H(img=img)
    probe = np.array([[-8.0, 0.0], [-4.0, 3.0], [-10.0, -5.0]])
    truth = project(H, probe)
    noisy = []
    for _ in range(30):
        jitter = np.eye(3)
        jitter[:2, 2] = rng.normal(0, 0.15, 2)  # ~15 cm of court jitter per frame
        noisy.append(H @ jitter)
    raw_err = np.mean([np.abs(project(h, probe) - truth).mean() for h in noisy])
    sm = smooth_homographies(noisy, img, spec=FIBA, window=7)
    sm_err = np.mean([np.abs(project(h, probe) - truth).mean() for h in sm[3:-3]])
    assert sm_err < 0.6 * raw_err

    # a camera cut: the second segment's view must not leak into the first
    other = camera_H(img=img) @ np.array([[1, 0, 6.0], [0, 1, 0], [0, 0, 1]])
    seq = [H] * 5 + [other] * 5
    seg = np.array([0] * 5 + [1] * 5)
    out = smooth_homographies(seq, img, seg, spec=FIBA, window=5)
    assert np.abs(project(out[4], probe) - truth).max() < 1e-3


def test_smoothing_fills_short_gaps_only():
    img = (1280, 720)
    H = camera_H(img=img)
    seq = [H, H, None, None, H, None, None, None, None, None, None, H]
    out = smooth_homographies(seq, img, spec=FIBA, window=3, max_gap=3)
    assert out[2] is not None and out[3] is not None
    assert all(out[i] is None for i in range(5, 11))


def test_read_yolo_pose_labels(tmp_path):
    kp = " ".join(["0.5 0.25 2"] + ["0 0 0"] * 32)
    (tmp_path / "a.txt").write_text(f"0 0.5 0.5 1 1 {kp}\n", encoding="utf-8")
    (obj,) = read_yolo_pose_labels(tmp_path / "a.txt", 576, 576)
    assert obj["kpts"].shape == (33, 2)
    assert obj["kpts"][0] == pytest.approx([288.0, 144.0])
    assert np.isnan(obj["kpts"][1:]).all()
    assert obj["xyxy"] == pytest.approx([0, 0, 576, 576])


def test_court_agreement_m():
    from playread.court.keypoints import court_agreement_m

    H = camera_H()
    feet = project(H, np.array([[-5.0, 1.0], [2.0, -3.0]]))
    shifted = H @ np.array([[1, 0, 0.0], [0, 1, 0.7], [0, 0, 1]])  # court moved 0.7 m along y
    assert court_agreement_m(H, H, feet) == pytest.approx([0, 0], abs=1e-9)
    assert court_agreement_m(H, shifted, feet) == pytest.approx([0.7, 0.7], abs=1e-6)
    assert len(court_agreement_m(H, H, np.empty((0, 2)))) == 0


def test_plausible_view_rejects_mirrored_and_off_court_fits():
    from playread.court.keypoints import plausible_view

    img = (1280, 720)
    H = camera_H(img=img)
    assert plausible_view(H, img, FIBA)
    mirror_x = np.diag([-1.0, 1.0, 1.0])  # left/right swapped
    assert not plausible_view(H @ mirror_x, img, FIBA)
    mirror_y = np.diag([1.0, -1.0, 1.0])  # near/far swapped
    assert not plausible_view(H @ mirror_y, img, FIBA)
    far_away = H @ np.array([[1, 0, -60.0], [0, 1, 0], [0, 0, 1]])  # image center 60 m off
    assert not plausible_view(far_away, img, FIBA)
    # High framing: the image center is beyond the far sideline, a point lower down is not.
    high = np.array([[1, 0, 0], [0, 1, 0.45 * img[1]], [0, 0, 1]]) @ H  # picture shifted down
    assert not plausible_view(high, img, FIBA)
    assert plausible_view(high, img, FIBA, probe_px=(img[0] / 2, 0.8 * img[1]))
    assert not plausible_view(high @ mirror_x, img, FIBA, probe_px=(img[0] / 2, 0.8 * img[1]))


def test_smoothing_follows_a_pan_across_the_court():
    """The reference points move with the camera, so a steady pan is neither lagged nor bent."""
    img = (1280, 720)
    seq = [
        camera_H(img=img) @ np.array([[1, 0, dx], [0, 1, 0], [0, 0, 1]])
        for dx in np.linspace(6, -6, 25)
    ]
    gap = [None if i in (10, 11) else h for i, h in enumerate(seq)]
    out = smooth_homographies(gap, img, spec=FIBA, window=5, max_gap=3)
    look = np.array([[640.0, 600.0], [300.0, 500.0]])
    for h, o in list(zip(seq, out, strict=True))[2:-2]:
        assert np.abs(image_to_court(o, look) - image_to_court(h, look)).max() < 0.1


def test_fit_accepts_a_camera_framed_high():
    """Stands in the upper half of the picture: the image center is off the court (g1)."""
    img = (1280, 720)
    L, W = FIBA.half_length, FIBA.half_width
    court = np.float32([[-L, -W], [L, -W], [L, W], [-L, W]])
    H = cv2.getPerspectiveTransform(
        court, np.float32([[-600, 1000], [1500, 1000], [1100, 450], [100, 450]])
    )
    pos = keypoint_court_positions(FIBA)
    k = np.full((33, 2), np.nan)
    ok = np.isfinite(pos).all(1)
    k[ok] = project(H, pos[ok])
    assert fit_keypoint_homography(k, FIBA, image_size=img).H is not None
    mirror = k.copy()
    mirror[:, 0] = img[0] - mirror[:, 0]
    assert fit_keypoint_homography(mirror, FIBA, image_size=img).H is None


def test_fit_fails_when_only_the_half_court_line_and_one_point_are_seen():
    k = visible_kpts(camera_H())
    keep = {"mid_far", "center", "mid_near", "left_ft_center"}
    for i, n in enumerate(ROBOFLOW_COURT_33):
        if n not in keep:
            k[i] = np.nan
    assert np.isfinite(k).all(1).sum() == 4
    assert fit_keypoint_homography(k, FIBA).H is None
    i = ROBOFLOW_COURT_33.index("left_ft_far")
    k[i] = visible_kpts(camera_H())[i]
    assert fit_keypoint_homography(k, FIBA).H is not None
