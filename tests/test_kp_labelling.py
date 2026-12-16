import numpy as np
import pytest

from tests import CV_SKIP

cv2 = pytest.importorskip("cv2", reason=CV_SKIP)
pytest.importorskip("supervision", reason=CV_SKIP)  # cv.cvat imports cv.detector

from playread.court.homography import landmarks, project  # noqa: E402
from playread.court.keypoints import ROBOFLOW_COURT_33  # noqa: E402
from playread.court.spec import FIBA  # noqa: E402
from playread.cv.cvat import keypoint_names, label_name_map, skeletons_from_shapes  # noqa: E402
from playread.cv.kp_labelling import (  # noqa: E402
    court_bbox,
    free_of_cuts,
    in_game_segments,
    label_qa,
    split_of,
    spread_pick,
    to_model_layout,
    yolo_pose_line,
)

SIZE = (1280, 720)


def broadcast_H():
    """Main-camera-like view: far sideline across the upper image, near corners off-frame."""
    court = np.float32([[-14, 7.5], [14, 7.5], [14, -7.5], [-14, -7.5]])
    img = np.float32([[200, 200], [1080, 200], [1580, 700], [-300, 700]])
    return cv2.getPerspectiveTransform(court, img)


def labelled(H, names=None):
    lm = landmarks(FIBA)
    names = names or keypoint_names(FIBA)
    out = {}
    for n in names:
        u, v = project(H, np.array([lm[n]]))[0]
        if 0 <= u <= SIZE[0] and 0 <= v <= SIZE[1]:
            out[n] = (float(u), float(v), 2)
    return out


def test_free_of_cuts_and_split():
    t = np.arange(0, 10, 0.5)
    cut = np.zeros_like(t)
    cut[10] = 1.0  # cut at t = 5 s
    ok = free_of_cuts(t, cut, 0.5, 1.0)
    assert not ok[(t > 4.0) & (t < 6.0)].any() and ok[(t <= 4.0) | (t >= 6.0)].all()
    assert free_of_cuts(t, np.zeros_like(t), 0.5, 1.0).all()
    assert [split_of(x, 240, 5) for x in (0, 959, 960, 1199, 1200)] == [
        "train",
        "train",
        "val",
        "val",
        "train",
    ]


def test_spread_pick_gaps_exclusions_and_rejections():
    t = np.arange(0, 1000, 0.1)
    rejected = set()

    def accept(i):
        if 200 <= t[i] < 300:  # e.g. a time-out with no game view
            rejected.add(i)
            return False
        return True

    idx = spread_pick(t, 20, 30.0, taken_t=np.array([500.0]), exclude_gap_s=20.0, accept=accept)
    picked = t[idx]
    assert len(idx) == 20 and idx == sorted(idx)
    assert np.diff(picked).min() >= 30.0
    assert np.abs(picked - 500.0).min() >= 20.0
    assert not ((picked >= 200) & (picked < 300)).any() and rejected
    assert picked.min() < 60 and picked.max() > 940  # spread over the whole game
    assert len(spread_pick(np.arange(0, 100.0), 50, 10.0)) == 10  # gaps limit the count


def test_skeletons_from_shapes():
    labels = {1: "court", 2: "left_corner_far", 3: "center", 4: "mid_far", 9: "player"}

    def el(lid, u, v, outside=False, occluded=False):
        return {"label_id": lid, "points": [u, v], "outside": outside, "occluded": occluded}

    shapes = [
        {"type": "rectangle", "frame": 0, "label_id": 9, "points": [0, 0, 1, 1]},
        {
            "type": "skeleton",
            "frame": 1,
            "label_id": 1,
            "id": 5,
            "elements": [el(2, 10, 20), el(3, 30, 40, occluded=True), el(4, 0, 0, outside=True)],
        },
        {"type": "skeleton", "frame": 1, "label_id": 1, "id": 6, "elements": [el(2, 99, 99)]},
    ]
    sk, count = skeletons_from_shapes(shapes, ["a.jpg", "b.jpg"], labels)
    assert list(sk) == ["b.jpg"] and count == {"b.jpg": 2}
    assert sk["b.jpg"] == {
        "left_corner_far": (10.0, 20.0, 2),
        "center": (30.0, 40.0, 1),
        "mid_far": (0.0, 0.0, 0),
    }


def test_to_model_layout_drops_and_keeps_the_right_points():
    pts = {"left_corner_far": (1, 2, 2), "cc_far": (3, 4, 2), "center": (5, 6, 1)}
    pts["right_corner_near"] = (7, 8, 0)  # outside: not labelled
    k = to_model_layout(pts)
    assert k.shape == (33, 3)
    i = {n: j for j, n in enumerate(ROBOFLOW_COURT_33)}
    assert tuple(k[i["left_corner_far"]]) == (1, 2, 2) and tuple(k[i["center"]]) == (5, 6, 1)
    assert (k[:, 2] > 0).sum() == 2  # cc_far has no slot; rims etc. stay 0


def test_label_qa_clean_moved_and_mirrored_labels():
    H = broadcast_H()
    pts = labelled(H)
    q = label_qa(pts, FIBA, SIZE)
    assert q.ok and q.n_points >= 10 and q.rmse_px < 1e-3

    moved = dict(pts)
    u, v, _ = moved["left_ft_far"]
    moved["left_ft_far"] = (u + 30.0, v, 2)  # one point dragged 30 px off
    q = label_qa(moved, FIBA, SIZE)
    assert not q.ok and q.outliers == ("left_ft_far",) and q.worst == "left_ft_far"

    def swap(n):
        return n.replace("left", "@").replace("right", "left").replace("@", "right")

    mirrored = {swap(n): p for n, p in pts.items()}  # left/right labels swapped everywhere
    q = label_qa(mirrored, FIBA, SIZE)
    assert q.H is not None and not q.plausible and not q.ok

    few = dict(list(pts.items())[:3])
    assert label_qa(few, FIBA, SIZE).H is None


def test_label_qa_high_camera_and_border_points():
    # Camera framed high, as in the g1 arena: the court fills the lower half of the picture and
    # the image center lands well beyond the far sideline. Correct labels must still pass.
    court = np.float32([[-14, 7.5], [14, 7.5], [14, -7.5], [-14, -7.5]])
    img = np.float32([[300, 420], [980, 420], [1700, 760], [-420, 760]])
    H = cv2.getPerspectiveTransform(court, img)
    pts = labelled(H)
    q = label_qa(pts, FIBA, SIZE)
    assert q.ok and q.plausible and q.on_border == ()

    clamped = dict(pts)
    u, v, _ = clamped["left_ft_far"]
    clamped["left_ft_far"] = (0.0, v, 2)  # dragged past the left edge, CVAT kept it on x = 0
    q = label_qa(clamped, FIBA, SIZE)
    assert q.on_border == ("left_ft_far",) and not q.ok


def test_court_bbox_and_yolo_line():
    H = broadcast_H()
    x0, y0, x1, y1 = court_bbox(H, FIBA, SIZE)
    assert x0 == pytest.approx(0, abs=2) and x1 == pytest.approx(SIZE[0], abs=2)
    assert y0 == pytest.approx(200, abs=2) and y1 == pytest.approx(700, abs=2)  # near sideline

    k = to_model_layout(labelled(H))
    p = yolo_pose_line(k, (x0, y0, x1, y1), SIZE).split()
    assert len(p) == 5 + 33 * 3 and p[0] == "0"
    v = np.array(p[5:], float).reshape(33, 3)
    lab = v[:, 2] > 0
    assert lab.any() and (v[~lab] == 0).all()
    np.testing.assert_allclose(v[lab, :2] * SIZE, k[lab, :2], atol=1e-3)
    assert set(v[:, 2]) <= {0.0, 2.0}


def test_in_game_segments_drops_replays_and_gaps():
    import pandas as pd

    seg = pd.DataFrame(
        {"start_frame": [0, 100, 300], "end_frame": [50, 200, 400], "replay": [False, True, False]}
    )
    frames = np.array([10, 50, 75, 150, 300, 401])
    assert in_game_segments(frames, seg).tolist() == [True, True, False, False, True, False]


def test_label_name_map_includes_skeleton_points():
    labels = [
        {"id": 1, "name": "player"},
        {"id": 2, "name": "court", "sublabels": [{"id": 3, "name": "center"}]},
    ]
    assert label_name_map(labels) == {1: "player", 2: "court", 3: "center"}
