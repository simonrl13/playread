import numpy as np
import pandas as pd
import pytest

from tests import CV_SKIP, TORCH_SKIP

pytest.importorskip("cv2", reason=CV_SKIP)
pytest.importorskip("supervision", reason=CV_SKIP)
pytest.importorskip("ultralytics", reason=TORCH_SKIP)

from playread.cv.run import TrackRunConfig, affine_fit, retrack  # noqa: E402


def test_affine_fit_recovers_affine_homography():
    A = np.array([[1.01, 0.02, 15.0], [-0.01, 0.99, -4.0], [0, 0, 1]])
    np.testing.assert_allclose(affine_fit(A, (1080, 1920)), A[:2], atol=1e-6)


def test_retrack_with_warps_and_an_empty_frame():
    rows = []
    for f in (0, 2, 6, 8):  # frame 4 has no detections
        for x in (100.0, 600.0):
            dx = 4.0 * f
            rows.append(
                dict(
                    frame=f,
                    t=f / 30,
                    cls="player",
                    conf=0.9,
                    x0=x + dx,
                    y0=300.0,
                    x1=x + dx + 60,
                    y1=480.0,
                )
            )
    dets = pd.DataFrame(rows)
    frames = pd.DataFrame({"frame": [0, 2, 4, 6, 8], "cut": [1.0, 0, 0, 0, 0]})
    shift = [1, 0, 8.0, 0, 1, 0]  # camera pans 8 px per sampled frame
    warps = [None, shift, shift, shift, shift]
    cfg = TrackRunConfig(
        stride=2,
        trackers={
            "iou": {"kind": "iou"},
            "botsort": {"kind": "botsort", "track_buffer": 30, "gmc_method": "external"},
        },
    )
    out = retrack(dets, frames, warps, cfg, 30.0)
    assert {"trk_iou", "trk_botsort"} <= set(out.columns)
    assert len(out) == len(dets)


def test_overlay_flags_inside_truncated_and_edges():
    from playread.cv.overlay import overlay_flags, scale_boxes

    ov = scale_boxes([[230, 625, 1080, 695]], (1920, 1080))
    np.testing.assert_allclose(ov[0], [345, 937.5, 1620, 1042.5])
    boxes = np.array(
        [
            [500, 960, 540, 1040],  # under the scorebug -> inside
            [700, 850, 760, 950],  # feet behind the scorebug -> truncated
            [100, 300, 160, 450],  # clear
            [0, 300, 40, 450],  # cut by the left edge -> truncated
        ]
    )
    inside, trunc = overlay_flags(boxes, ov, (1920, 1080))
    assert inside.tolist() == [True, False, False, False]
    assert trunc.tolist() == [False, True, False, True]
