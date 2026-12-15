import numpy as np
import pytest

from tests import CV_SKIP

cv2 = pytest.importorskip("cv2", reason=CV_SKIP)

from playread.court.homography import project  # noqa: E402
from playread.court.keypoints import keypoint_court_positions  # noqa: E402
from playread.court.spec import NBA  # noqa: E402
from playread.cv.keypoint_eval import evaluate_frame, summarize  # noqa: E402


def view(shift_m: float = 0.0) -> np.ndarray:
    L, W = NBA.half_length, NBA.half_width
    court = np.float32([[-L, -W], [L, -W], [L, W], [-L, W]])
    img = np.float32([[-300, 560], [900, 560], [500, 120], [80, 120]])
    H = cv2.getPerspectiveTransform(court, img)
    return H @ np.array([[1, 0, shift_m], [0, 1, 0], [0, 0, 1]])


def kpts(H) -> np.ndarray:
    c = keypoint_court_positions(NBA)
    k = np.full((33, 2), np.nan)
    ok = np.isfinite(c).all(1)
    k[ok] = project(H, c[ok])
    inside = (k >= 0).all(1) & (k < 576).all(1)
    k[~inside] = np.nan
    return k


def test_perfect_prediction():
    gt = kpts(view())
    conf = np.where(np.isfinite(gt).all(1), 0.9, 0.0)
    r = evaluate_frame(np.nan_to_num(gt), conf, gt, NBA)
    assert r.fit_ok and r.gt_fit_ok
    assert r.n_tp_vis == r.n_gt == r.n_pred
    assert r.err_m.max() < 1e-6 and r.dist_px.max() < 1e-9
    s = summarize([r])
    assert s["fit_rate"] == 1 and s["pck_5px"] == 1 and s["vis_precision"] == 1
    assert s["err_m_median"] < 1e-6


def test_shifted_prediction_gives_error_in_meters():
    gt = kpts(view())
    pred = kpts(view(shift_m=0.4))  # every predicted point drawn 0.4 m off along x
    both = np.isfinite(gt).all(1) & np.isfinite(pred).all(1)
    conf = np.where(both, 0.9, 0.0)
    r = evaluate_frame(np.nan_to_num(pred), conf, gt, NBA)
    assert np.median(r.err_m) == pytest.approx(0.4, abs=1e-6)


def test_missed_points_and_failed_fit_are_counted():
    gt = kpts(view())
    conf = np.zeros(33)  # nothing predicted
    r = evaluate_frame(np.zeros((33, 2)), conf, gt, NBA)
    assert not r.fit_ok and r.n_pred == 0
    s = summarize([r, evaluate_frame(np.nan_to_num(gt), np.full(33, 0.9), gt, NBA)])
    assert s["fit_rate"] == 0.5
    assert s["vis_recall"] == pytest.approx(0.5)
    assert s["pck_5px"] == pytest.approx(0.5)  # the missed frame's points count as wrong
