"""CV building blocks that need no GPU / video (skipped if the cv extra is not installed)."""

import numpy as np
import pytest

from tests import CV_SKIP

cv2 = pytest.importorskip("cv2", reason=CV_SKIP)
sv = pytest.importorskip("supervision", reason=CV_SKIP)

from playread.court import FIBA  # noqa: E402
from playread.court.homography import (  # noqa: E402
    fit_homography,
    landmarks,
    project,
    reprojection_error_px,
)
from playread.cv.teams import cluster_teams, vote_per_track  # noqa: E402
from playread.tracking.project import feet_points, frame_rows, to_court  # noqa: E402
from playread.tracking.tracker import PlayerTracker, TrackerConfig, iou_matrix  # noqa: E402

# a plausible broadcast view: court -> image
H_TRUE = np.array([[40.0, -8.0, 640.0], [0.0, -15.0, 400.0], [0.0, -0.02, 1.0]])


def test_homography_recovers_known_view():
    lm = landmarks(FIBA)
    names = ["mid_far", "mid_near", "cc_left", "cc_right", "left_3pt_top", "right_3pt_top"]
    court = np.array([lm[n] for n in names])
    img = project(H_TRUE, court)
    H, inl = fit_homography(img, court)
    assert inl.all() and reprojection_error_px(H, img, court).max() < 1e-3
    # pixel -> court round trip for a player's feet
    xy = to_court(H, project(H_TRUE, np.array([[3.0, -2.0]])))
    assert np.allclose(xy, [[3.0, -2.0]], atol=1e-4)


def test_frame_rows_drop_off_court_people():
    feet_court = np.array([[3.0, -2.0], [0.0, 12.0]])  # second one is in the stands
    feet_img = project(H_TRUE, feet_court)
    boxes = np.c_[feet_img[:, 0] - 10, feet_img[:, 1] - 60, feet_img[:, 0] + 10, feet_img[:, 1]]
    assert np.allclose(feet_points(boxes), feet_img)
    rows = frame_rows(game_id="g", frame=0, t=0.0, H_court_to_img=H_TRUE,
                      track_ids=np.array([1, 2]), boxes=boxes, team_ids=["a", "b"],
                      conf=np.array([0.9, 0.9]), spec=FIBA)  # fmt: skip
    assert [r["entity_id"] for r in rows] == ["trk1"]
    assert rows[0]["source"] == "cv" and rows[0]["x"] == pytest.approx(3.0)


def test_tracker_keeps_ids_and_resets():
    trk = PlayerTracker(TrackerConfig(minimum_consecutive_frames=1))
    ids = []
    for k in range(5):
        boxes = np.array([[100 + 5 * k, 100, 140 + 5 * k, 200], [400, 100, 440, 200]], float)
        det = sv.Detections(xyxy=boxes, confidence=np.array([0.9, 0.9]))
        ids.append(tuple(trk.update(det).tracker_id))
    assert len(set(ids)) == 1 and len(set(ids[0])) == 2
    trk.reset()
    det = sv.Detections(xyxy=np.array([[400, 100, 440, 200]], float), confidence=np.array([0.9]))
    assert trk.update(det).tracker_id[0] not in ids[0]  # no identity across a cut


def test_iou():
    a = np.array([[0, 0, 10, 10]], float)
    assert iou_matrix(a, np.array([[5, 0, 15, 10]], float))[0, 0] == pytest.approx(1 / 3)


def test_team_clusters_light_dark_refs():
    rng = np.random.default_rng(0)
    light = rng.normal([230, 128, 128], 3, (40, 3))
    dark = rng.normal([40, 130, 115], 3, (40, 3))
    refs = rng.normal([90, 170, 150], 3, (8, 3))
    lab = cluster_teams(np.vstack([light, dark, refs]))
    assert (lab[:40] == 0).all() and (lab[40:80] == 1).all() and (lab[80:] == 2).all()
    assert vote_per_track(np.array([7, 7, 7]), np.array([1, 1, 0])) == {7: 1}
