"""CV tracking run: one video pass (detect, camera, all trackers side by side), then offline
assembly (segments, replays, teams, stitching, ball holder) into a TrackingFrame.

Trackers compared on identical detections:
- iou:      our SORT-style IoU tracker (Phase 2 baseline)
- bytetrack: ultralytics ByteTrack with a longer lost-track buffer
- botsort:  ultralytics BoT-SORT with sparse-optical-flow camera-motion compensation
All are reset at every camera cut.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd
import supervision as sv

from playread.court.spec import CourtSpec
from playread.cv.camera import CameraTracker
from playread.cv.detector import BALL, PLAYER, REFEREE, Detector, UltralyticsTracker
from playread.cv.segments import (
    SegmentConfig,
    flag_replays,
    gray_patch,
    scoreboard_similarity,
    split_segments,
    thumbnail,
)
from playread.cv.shot_filter import cut_score, hsv_hist
from playread.cv.teams import cluster_teams, torso_color
from playread.data.schema import COLUMN_NAMES, coerce
from playread.tracking.ball import BallHolderConfig, raw_holders, smooth_holders
from playread.tracking.project import feet_points, on_court, to_court
from playread.tracking.stitch import StitchConfig, interpolate_gaps, stitch
from playread.tracking.tracker import PlayerTracker, TrackerConfig

TEAM_NAMES = {0: "team_light", 1: "team_dark"}


@dataclass
class TrackRunConfig:
    stride: int = 1
    # name -> {"kind": iou | bytetrack | botsort, **tracker params}
    trackers: dict = field(
        default_factory=lambda: {
            "iou": {"kind": "iou"},
            "bytetrack": {"kind": "bytetrack", "track_buffer": 90},
            "botsort_nocmc": {"kind": "botsort", "track_buffer": 90, "gmc_method": None},
            # camera-motion compensation from our own camera tracker (prev -> current image)
            "botsort": {"kind": "botsort", "track_buffer": 90, "gmc_method": "external"},
        }
    )
    iou_tracker: TrackerConfig = field(default_factory=TrackerConfig)
    segments: SegmentConfig = field(default_factory=SegmentConfig)
    stitch: StitchConfig = field(default_factory=StitchConfig)
    ball: BallHolderConfig = field(default_factory=BallHolderConfig)
    scoreboard_box: tuple = (230, 625, 1080, 695)
    court_margin: float = 1.0
    team_margin: float = 0.5


def _match_back(det: sv.Detections, tracked: sv.Detections) -> np.ndarray:
    """Per input detection, the tracker id PlayerTracker gave it (-1 if unconfirmed)."""
    ids = np.full(len(det), -1, int)
    if len(tracked) == 0 or tracked.tracker_id is None:
        return ids
    for box, tid in zip(tracked.xyxy, tracked.tracker_id, strict=True):
        k = np.flatnonzero(np.all(np.isclose(det.xyxy, box, atol=1e-3), axis=1))
        if len(k):
            ids[k[0]] = int(tid)
    return ids


def video_pass(
    video: str,
    start_s: float,
    dur_s: float,
    det: Detector,
    cam: CameraTracker,
    spec: CourtSpec,
    cfg: TrackRunConfig,
    progress_every: int = 1000,
):
    """-> frames (frame, t, cut, how, H), dets (one row per detection with tracker ids),
    scoreboard patches, thumbnails."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    f0, f1 = int(start_s * fps), int((start_s + dur_s) * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    trackers = {}
    for name, spec_ in cfg.trackers.items():
        params = {k: v for k, v in spec_.items() if k != "kind"}
        if spec_["kind"] == "iou":
            trackers[name] = PlayerTracker(cfg.iou_tracker, frame_rate=int(round(fps / cfg.stride)))
        else:
            trackers[name] = UltralyticsTracker(spec_["kind"], **params)
    frames, rows, sb, th = [], [], [], []
    prev, H_prev = None, None
    for i in range(f0, f1):
        if not cap.grab():
            break
        if (i - f0) % cfg.stride:
            continue
        _, img = cap.retrieve()
        t = i / fps
        h = hsv_hist(img)
        cut = cut_score(prev, h) if prev is not None else 1.0
        prev = h
        if cut > cfg.segments.cut_threshold:
            cam.reset()
            H_prev = None
            for tr in trackers.values():
                tr.reset()
        d = det.detect(img)
        names = d.data["class_name"]
        people = d[(names == PLAYER) | (names == REFEREE)]
        H, how = cam.update(img, people.xyxy if len(people) else None)
        warp = None
        if H is not None and H_prev is not None:
            M = H @ np.linalg.inv(H_prev)  # image(prev) -> image(now)
            warp = (M / M[2, 2])[:2]
        H_prev = H
        ids = {}
        for name, tr in trackers.items():
            if isinstance(tr, PlayerTracker):
                ids[name] = _match_back(people, tr.update(people))
            else:
                ids[name] = tr.update(people, img, warp=warp)
        xy = to_court(H, feet_points(people.xyxy)) if H is not None and len(people) else None
        for k in range(len(people)):
            col = torso_color(img, people.xyxy[k])
            rows.append(
                dict(
                    frame=i,
                    t=t,
                    cls=str(people.data["class_name"][k]),
                    conf=float(people.confidence[k]),
                    x0=people.xyxy[k, 0],
                    y0=people.xyxy[k, 1],
                    x1=people.xyxy[k, 2],
                    y1=people.xyxy[k, 3],
                    x=xy[k, 0] if xy is not None else np.nan,
                    y=xy[k, 1] if xy is not None else np.nan,
                    L=col[0],
                    A=col[1],
                    B=col[2],
                    **{f"trk_{n}": int(v[k]) for n, v in ids.items()},
                )
            )
        for b in d[names == BALL]:
            box, _, conf = b[0], b[1], b[2]
            rows.append(
                dict(
                    frame=i,
                    t=t,
                    cls=BALL,
                    conf=float(conf),
                    x0=box[0],
                    y0=box[1],
                    x1=box[2],
                    y1=box[3],
                    x=np.nan,
                    y=np.nan,
                )
            )
        frames.append(
            dict(frame=i, t=t, cut=cut, how=how, H=H.ravel().tolist() if H is not None else None)
        )
        sb.append(gray_patch(img, cfg.scoreboard_box))
        th.append(thumbnail(img))
        if progress_every and len(frames) % progress_every == 0:
            print(f"  {len(frames)} frames, t={t:.0f}s", flush=True)
    cap.release()
    dets = pd.DataFrame(rows)
    for c in [c for c in dets.columns if c.startswith("trk_")]:
        dets[c] = dets[c].fillna(-1).astype(int)
    return pd.DataFrame(frames), dets, np.array(sb), np.array(th), fps


def segment_table(frames, sb, th, cfg: TrackRunConfig):
    seg = split_segments(frames, cfg.segments)
    sim = scoreboard_similarity(sb)
    return seg, flag_replays(frames, seg, sim, th, cfg.segments)


def assign_team_labels(people: pd.DataFrame, spec: CourtSpec, cfg: TrackRunConfig) -> np.ndarray:
    """Per detection: 0/1 (k-means on torso colour of players standing on the court),
    2 = referee class, -1 unknown."""
    lab = np.full(len(people), -1)
    xy = people[["x", "y"]].to_numpy(float)
    ok = np.isfinite(xy).all(axis=1)
    on = np.zeros(len(people), bool)
    on[ok] = on_court(xy[ok], spec, cfg.team_margin)
    is_player = (people["cls"] == PLAYER).to_numpy()
    cols = people[["L", "A", "B"]].to_numpy(float)
    use = on & is_player & np.isfinite(cols).all(axis=1)
    if use.sum() >= 10:
        lab[use] = cluster_teams(cols[use], k=2)
        # label off-court / unused player detections by nearest team centroid
        cents = np.array([np.nanmedian(cols[use][lab[use] == k], axis=0) for k in (0, 1)])
        rest = is_player & ~use & np.isfinite(cols).all(axis=1)
        if rest.any():
            d = np.linalg.norm(cols[rest][:, None] - cents[None], axis=2)
            lab[rest] = d.argmin(axis=1)
    lab[(people["cls"] == REFEREE).to_numpy()] = 2
    return lab


def assemble(
    frames: pd.DataFrame,
    dets: pd.DataFrame,
    seg: np.ndarray,
    segs: pd.DataFrame,
    tracker: str,
    spec: CourtSpec,
    cfg: TrackRunConfig,
    *,
    do_stitch: bool,
    game_id: str,
    fps: float,
):
    """-> (TrackingFrame of players at the video rate, ball holder table, per-track stats).
    Referees and off-court people are dropped; replay segments are dropped (de-duplication)."""
    seg_of = pd.Series(seg, index=frames["frame"].to_numpy())
    people = dets[dets["cls"] != BALL].copy()
    people["seg_id"] = people["frame"].map(seg_of).fillna(-1).astype(int)
    people["team"] = assign_team_labels(people, spec, cfg)
    people["track_id"] = people[f"trk_{tracker}"]
    keep_segs = set(segs.loc[~segs["replay"], "seg_id"]) if len(segs) else set()
    people = people[people["seg_id"].isin(keep_segs) & (people["track_id"] >= 0)]
    if do_stitch:
        people = stitch(people, cfg.stitch)
    else:
        people["stitched_id"] = [
            f"{s}_{t}" for s, t in zip(people["seg_id"], people["track_id"], strict=True)
        ]
    people = people[people["stitched_id"].notna()]
    # one team / class per entity by vote
    votes = people.groupby("stitched_id")["team"].agg(lambda s: int(s.mode().iloc[0]))
    people["team_vote"] = people["stitched_id"].map(votes)
    xy = people[["x", "y"]].to_numpy(float)
    people = people[np.isfinite(xy).all(axis=1)]
    people = people[on_court(people[["x", "y"]].to_numpy(float), spec, cfg.court_margin)]
    players = people[people["team_vote"].isin([0, 1])]
    tf = pd.DataFrame(
        {
            "game_id": game_id,
            "frame": players["frame"],
            "t": players["t"],
            "entity_id": players["stitched_id"].astype(str),
            "team_id": players["team_vote"].map(TEAM_NAMES),
            "jersey": None,
            "x": players["x"],
            "y": players["y"],
            "z": np.nan,
            "source": "cv",
            "conf": players["conf"],
        }
    )
    if do_stitch:
        tf = interpolate_gaps(tf, fps, cfg.stitch.max_interp_s, step=cfg.stride)
    tf = coerce(tf[list(COLUMN_NAMES)])
    # ball holder (image space: boxes of the kept players at each frame)
    boxes = players.rename(columns={"stitched_id": "entity_id"})[
        ["frame", "entity_id", "x0", "y0", "x1", "y1"]
    ]
    in_game = frames[frames["frame"].map(seg_of).isin(keep_segs)]
    balls = dets[dets["cls"] == BALL]
    holders = smooth_holders(raw_holders(in_game, balls, boxes, cfg.ball), cfg.ball)
    return tf, holders


def track_stats(tf: pd.DataFrame) -> dict:
    """Track count and durations (seconds from first to last sample of each entity)."""
    if tf.empty:
        return dict(tracks=0)
    span = tf.groupby("entity_id")["t"].agg(lambda s: s.max() - s.min())
    per_frame = tf.groupby("frame")["entity_id"].nunique()
    return dict(
        tracks=int(len(span)),
        median_track_s=round(float(span.median()), 2),
        mean_track_s=round(float(span.mean()), 2),
        tracks_ge_5s=int((span >= 5).sum()),
        players_per_frame_median=float(per_frame.median()),
    )
