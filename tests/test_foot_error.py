import numpy as np
import pytest

from tests import CV_SKIP

pytest.importorskip("cv2", reason=CV_SKIP)

from playread.court.homography import project  # noqa: E402
from playread.court.spec import FIBA  # noqa: E402
from playread.tracking.foot_error import (  # noqa: E402
    FootErrorConfig,
    frame_foot_errors,
    match_poses,
    summarize,
)

H = np.array([[40.0, 0, 640], [0, -40.0, 400], [0, 0, 1]])  # 40 px per meter, +y up
CFG = FootErrorConfig(ankle_height=0.05, ankle_height_range=(0.03, 0.08))


def scene(court_xy, box_off=(0.0, 0.0)):
    """Players 100 px tall; `box_off` moves the box bottom away from the feet (pixels)."""
    feet = project(H, np.array(court_xy, float))
    b = feet + np.array(box_off)
    boxes = np.c_[b[:, 0] - 20, b[:, 1] - 100, b[:, 0] + 20, b[:, 1]]
    ankle = feet - [0, 5]  # 5% of the box height above the floor
    ankles = np.stack([ankle - [8, 0], ankle + [8, 0]], axis=1)
    return boxes, (boxes, ankles, np.full((len(feet), 2), 0.9))


def test_error_splits_into_court_and_foot_parts():
    shifted = H @ np.array([[1, 0, -0.3], [0, 1, 0], [0, 0, 1]])  # puts everyone 0.3 m right
    boxes, poses = scene([[2, 3], [-5, -2], [20, 0]], box_off=(0, 8))  # 8 px low = 0.2 m
    df = frame_foot_errors(boxes, poses, shifted, H, FIBA, CFG)
    assert len(df) == 2  # the third is off the court
    assert df["court"].to_numpy() == pytest.approx([0.3, 0.3])
    assert df["foot"].to_numpy() == pytest.approx([0.2, 0.2])
    assert df["total"].to_numpy() == pytest.approx(np.hypot([0.3, 0.3], 0.2))
    assert df["dx"].to_numpy() == pytest.approx([0.3, 0.3])
    fixed = frame_foot_errors(boxes, poses, H, H, FIBA, CFG, foot_raise=0.08)
    assert fixed["total"].to_numpy() == pytest.approx([0, 0], abs=1e-6)
    s = summarize(df.assign(frame=[1, 2]))
    assert s["players_measured"] == 2 and s["total"]["median_m"] == pytest.approx(0.3606, abs=1e-3)


def test_unseen_ankles_and_shared_poses_are_not_measured():
    boxes, (pb, _, conf) = scene([[0, 0], [5, 0]])
    conf[1, 0] = 0.1
    assert match_poses(boxes, pb, conf, CFG).tolist() == [0, -1]
    twice = np.vstack([boxes[0], boxes[0] + 3])
    assert match_poses(twice, pb[:1], conf[:1], CFG).tolist() == [-1, -1]
