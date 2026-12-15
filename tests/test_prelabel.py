import numpy as np
import pytest

from tests import CV_SKIP

pytest.importorskip("cv2", reason=CV_SKIP)
pytest.importorskip("supervision", reason=CV_SKIP)

from playread.court.homography import fit_homography, landmarks  # noqa: E402
from playread.court.spec import FIBA  # noqa: E402
from playread.cv.cvat import SKELETON, keypoint_names, project_labels, to_cvat_shapes  # noqa: E402
from playread.cv.prelabel import Candidate, keypoint_prelabels, select_spread, view_of  # noqa: E402


def _H():
    # a frontal-ish view: court meters -> pixels, 40 px per meter, center at (640, 360)
    lm = landmarks(FIBA)
    names = ["left_corner_far", "left_corner_near", "right_corner_far", "right_corner_near"]
    court = np.array([lm[n] for n in names])
    img = np.c_[640 + 40 * court[:, 0], 360 - 40 * court[:, 1]]
    H, _ = fit_homography(img, court)
    return H


def test_keypoint_names_exclude_rims():
    names = keypoint_names(FIBA)
    assert len(names) == 33 and not any(n.endswith("_rim") for n in names)
    assert "left_ft_circle_top" in names


def test_keypoint_prelabels_visibility_and_overlay():
    kp = keypoint_prelabels(_H(), FIBA, (720, 1280), ignore_boxes=[(600, 340, 680, 380)])
    u, v, vis = kp["mid_far"]
    assert abs(u - 640) < 1e-6 and abs(v - 60) < 1e-6 and vis == 1
    assert kp["center"][2] == 0  # under the overlay box
    assert kp["left_corner_far"][2] == 1  # x = 640 - 560 = 80 px: inside


def test_offscreen_points_hidden_and_clipped():
    H = _H() @ np.diag([1.0, 1.0, 1.0])
    shift = np.array([[1, 0, 700], [0, 1, 0], [0, 0, 1.0]])  # move everything right
    kp = keypoint_prelabels(shift @ H, FIBA, (720, 1280))
    u, v, vis = kp["right_corner_far"]
    assert vis == 0 and u == 1279


def test_view_of_center_and_width():
    vx, vw = view_of(_H(), (720, 1280))
    assert abs(vx) < 1e-6 and abs(vw - 1279 / 40) < 1e-6


def test_select_spread_respects_gap_and_strata():
    cands = [Candidate(float(t), t, "a" if t < 50 else "b") for t in range(100)]
    picked = select_spread(cands, 6, min_gap_s=10)
    ts = [c.t for c in picked]
    assert len(picked) == 6
    assert min(np.diff(ts)) >= 10
    assert {c.stratum for c in picked} == {"a", "b"}


def test_project_labels_and_shapes():
    labels = project_labels(FIBA)
    sk = labels[-1]
    assert sk["name"] == SKELETON and len(sk["sublabels"]) == 33
    assert sk["svg"].count('data-type="element node"') == 33
    top = {lab["name"]: i + 1 for i, lab in enumerate(labels)}
    sub = {s["name"]: 100 + i for i, s in enumerate(sk["sublabels"])}
    recs = [
        {"image": "a.jpg", "boxes": [{"cls": "ball", "xyxy": [1, 2, 3, 4], "conf": 0.5}]},
        {"image": "b.jpg", "keypoints": {"mid_far": [10, 20, 1]}},
    ]
    shapes = to_cvat_shapes(recs, {"a.jpg": 0, "b.jpg": 1}, top, sub)
    assert shapes[0]["type"] == "rectangle" and shapes[0]["label_id"] == top["ball"]
    els = shapes[1]["elements"]
    assert len(els) == 33
    mf = next(e for e in els if e["label_id"] == sub["mid_far"])
    assert mf["points"] == [10.0, 20.0] and mf["outside"] is False
    assert sum(not e["outside"] for e in els) == 1
