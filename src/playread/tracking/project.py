"""Pixel -> court projection: per-frame detections + court->image homography -> TrackingFrame
rows (source="cv"). Players are projected at the bottom-center of the box (feet). The ball is
projected at the bottom of its box, which is only right when it is on the floor; z unknown."""

from __future__ import annotations

import numpy as np
import pandas as pd

from playread.court.homography import project
from playread.court.spec import CourtSpec
from playread.data.schema import BALL, COLUMN_NAMES, coerce


def feet_points(boxes: np.ndarray, foot_raise: float = 0.0) -> np.ndarray:
    """Bottom-center of each box, raised by `foot_raise` x the box height: the box ends at the
    nearest shoe, below the point between the feet (measured in docs/RESULTS.md)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    up = foot_raise * (boxes[:, 3] - boxes[:, 1])
    return np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3] - up]


def to_court(H_court_to_img: np.ndarray, img_pts: np.ndarray) -> np.ndarray:
    return project(np.linalg.inv(H_court_to_img), img_pts)


def on_court(xy: np.ndarray, spec: CourtSpec, margin: float = 1.0) -> np.ndarray:
    return (np.abs(xy[:, 0]) <= spec.half_length + margin) & (
        np.abs(xy[:, 1]) <= spec.half_width + margin
    )


def frame_rows(
    *,
    game_id: str,
    frame: int,
    t: float,
    H_court_to_img: np.ndarray,
    track_ids: np.ndarray,
    boxes: np.ndarray,
    team_ids: list[str],
    conf: np.ndarray,
    spec: CourtSpec,
    ball_box: np.ndarray | None = None,
    ball_conf: float | None = None,
    margin: float = 1.0,
) -> list[dict]:
    """TrackingFrame rows for one frame; players off the court (+margin) are dropped
    (bench, coaches, crowd)."""
    rows = []
    if len(boxes):
        xy = to_court(H_court_to_img, feet_points(boxes))
        keep = on_court(xy, spec, margin)
        for (x, y), tid, team, c in zip(
            xy[keep], track_ids[keep], np.asarray(team_ids, object)[keep], conf[keep], strict=True
        ):
            rows.append(
                dict(
                    game_id=game_id,
                    frame=frame,
                    t=t,
                    entity_id=f"trk{int(tid)}",
                    team_id=team,
                    jersey=None,
                    x=float(x),
                    y=float(y),
                    z=np.nan,
                    source="cv",
                    conf=float(c),
                )  # fmt: skip
            )
    if ball_box is not None:
        ((x, y),) = to_court(H_court_to_img, feet_points(ball_box))
        if on_court(np.array([[x, y]]), spec, margin)[0]:
            rows.append(
                dict(
                    game_id=game_id,
                    frame=frame,
                    t=t,
                    entity_id=BALL,
                    team_id=BALL,
                    jersey=None,
                    x=float(x),
                    y=float(y),
                    z=np.nan,
                    source="cv",
                    conf=float(ball_conf or 0),
                )  # fmt: skip
            )
    return rows


def to_frame(rows: list[dict]) -> pd.DataFrame:
    return coerce(pd.DataFrame(rows, columns=list(COLUMN_NAMES)))
