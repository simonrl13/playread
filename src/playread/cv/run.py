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
from playread.cv.camera import CameraTracker, lk_motion
from playread.cv.detector import BALL, PLAYER, REFEREE, Detector, UltralyticsTracker
from playread.cv.hidden_feet import feet_from_head, height_factor, stack_h
from playread.cv.overlay import overlay_flags, scale_boxes
from playread.cv.segments import (
    SegmentConfig,
    flag_replays,
    gray_patch,
    scoreboard_similarity,
    split_segments,
    thumbnail,
)
from playread.cv.shot_filter import cut_score, hsv_hist
from playread.cv.teams import cluster_teams, second_colour, teams_from_jersey, torso_color
from playread.data.schema import COLUMN_NAMES, coerce
from playread.tracking.ball import BallHolderConfig, raw_holders, smooth_holders
from playread.tracking.project import feet_points, on_court, to_court
from playread.tracking.stitch import StitchConfig, interpolate_gaps, split_team_switches, stitch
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
    # overlays (scorebug, logos) at overlay_ref_size; the frame size of the video
    overlays: tuple = ((230, 625, 1080, 695),)
    overlay_ref_size: tuple = (1280, 720)
    frame_size: tuple = (1280, 720)
    court_margin: float = 1.0
    team_margin: float = 0.5
    team_split_window: int = 0  # detections; cut tracks whose jersey color changes (0 = off)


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


def affine_fit(M: np.ndarray, shape, n: int = 8) -> np.ndarray:
    """Least-squares 2x3 affine approximation of an image homography over the frame (the
    trackers' camera-motion compensation only takes an affine warp; dropping M's projective
    row instead is off by tens of pixels at the image edges during pans)."""
    h, w = shape[:2]
    g = np.stack(np.meshgrid(np.linspace(0, w, n), np.linspace(0, h, n)), -1).reshape(-1, 2)
    p = cv2.perspectiveTransform(g[None].astype(np.float64), M)[0]
    A, *_ = np.linalg.lstsq(np.c_[g, np.ones(len(g))], p, rcond=None)
    return A.T


class TrackerBank:
    """All configured trackers side by side, fed the same detections each frame."""

    def __init__(self, cfg: TrackRunConfig, fps: float):
        self.trackers = {}
        for name, spec_ in cfg.trackers.items():
            params = {k: v for k, v in spec_.items() if k != "kind"}
            if spec_["kind"] == "iou":
                rate = int(round(fps / cfg.stride))
                self.trackers[name] = PlayerTracker(cfg.iou_tracker, frame_rate=rate)
            else:
                self.trackers[name] = UltralyticsTracker(spec_["kind"], **params)

    def reset(self) -> None:
        for tr in self.trackers.values():
            tr.reset()

    def update(self, people: sv.Detections, warp: np.ndarray | None) -> dict[str, np.ndarray]:
        """-> tracker name -> one id per detection (-1 = none). `warp`: 2x3 image motion
        previous -> current frame, for trackers with external camera-motion compensation."""
        ids = {}
        for name, tr in self.trackers.items():
            if isinstance(tr, PlayerTracker):
                ids[name] = _match_back(people, tr.update(people))
            else:
                ids[name] = tr.update(people, None, warp=warp)
        return ids


def video_pass(
    video: str,
    intervals: list[tuple[float, float]],
    det: Detector,
    cam: CameraTracker,
    spec: CourtSpec,
    cfg: TrackRunConfig,
    progress_every: int = 1000,
):
    """Video seconds `intervals` (e.g. clock-running stretches; sorted, non-overlapping) ->
    frames (frame, t, cut, how, H, warp), dets (one row per detection with tracker ids),
    scoreboard patches, thumbnails, fps. Each interval starts with a cut (state reset)."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    spans = [(int(a * fps), int(b * fps)) for a, b in intervals]
    bank = TrackerBank(cfg, fps)
    frames, rows, sb, th = [], [], [], []
    prev, pos = None, -1

    def _frames():
        nonlocal pos
        for f0, f1 in spans:
            if f0 - pos > 300 or f0 <= pos:  # far ahead: seek; close: grab through
                cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
                pos = f0 - 1
            while pos < f0 - 1:
                cap.grab()
                pos += 1
            for i in range(f0, f1):
                if not cap.grab():
                    return
                pos = i
                if (i - f0) % cfg.stride == 0:
                    yield i, i == f0

    for i, first in _frames():
        _, img = cap.retrieve()
        t = i / fps
        h = hsv_hist(img)
        cut = cut_score(prev, h) if prev is not None and not first else 1.0
        prev = h
        if cut > cfg.segments.cut_threshold:
            cam.reset()
            bank.reset()
        d = det.detect(img)
        names = d.data["class_name"]
        people = d[(names == PLAYER) | (names == REFEREE)]
        H, how = cam.update(img, people.xyxy if len(people) else None)
        M = cam.last_motion  # image(prev) -> image(now), from optical flow
        warp = affine_fit(M, img.shape) if M is not None else None
        ids = bank.update(people, warp)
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
            dict(
                frame=i,
                t=t,
                cut=cut,
                how=how,
                H=H.ravel().tolist() if H is not None else None,
                warp=warp.ravel().tolist() if warp is not None else None,
            )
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


def motion_pass(
    video: str,
    frames: pd.DataFrame,
    dets: pd.DataFrame,
    cam_cfg,
    progress_every: int = 2000,
) -> list:
    """Frame-to-frame camera motion (2x3 affine warp, or None) for the frames of an earlier
    video pass, from LK optical flow with people and overlays masked out. Cheap compared with
    detection: used to re-run the trackers from cached detections."""
    cam = CameraTracker(cam_cfg, [])
    boxes = {f: g[["x0", "y0", "x1", "y1"]].to_numpy() for f, g in dets.groupby("frame")}
    want = frames["frame"].to_numpy()
    cuts = dict(zip(want, frames["cut"].to_numpy() > 0.5, strict=True))
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(want[0]))
    out, prev, k = [], None, 0
    for i in range(int(want[0]), int(want[-1]) + 1):
        if not cap.grab():
            break
        if i != want[k]:
            continue
        _, img = cap.retrieve()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = cam._mask(img.shape, boxes.get(i))
        warp = None
        if prev is not None and not cuts[i]:
            M, n = lk_motion(prev[0], prev[1], gray, cam_cfg.lk_corners, cam_cfg.ransac_px)
            if M is not None and n >= cam_cfg.lk_min_inliers:
                warp = affine_fit(M / M[2, 2], img.shape)
        out.append(warp)
        prev = (gray, mask)
        k += 1
        if k == len(want):
            break
        if progress_every and k % progress_every == 0:
            print(f"  motion {k}/{len(want)}", flush=True)
    cap.release()
    return out + [None] * (len(want) - len(out))


def retrack(
    dets: pd.DataFrame, frames: pd.DataFrame, warps: list, cfg: TrackRunConfig, fps: float
) -> pd.DataFrame:
    """Re-run all configured trackers from cached detections (people rows) and per-frame
    warps; replaces the trk_* columns."""
    bank = TrackerBank(cfg, fps)
    people = dets[dets["cls"] != BALL]
    groups = dict(tuple(people.groupby("frame")))
    out = dets.drop(columns=[c for c in dets.columns if c.startswith("trk_")]).copy()
    cols = {n: np.full(len(dets), -1, int) for n in cfg.trackers}
    pos = pd.Series(np.arange(len(dets)), index=dets.index)
    for f, cut, warp in zip(frames["frame"], frames["cut"], warps, strict=True):
        if cut > cfg.segments.cut_threshold:
            bank.reset()
        warp = None if warp is None else np.asarray(warp, float).reshape(2, 3)
        g = groups.get(f)
        if g is None:
            bank.update(sv.Detections.empty(), warp)
            continue
        d = sv.Detections(
            xyxy=g[["x0", "y0", "x1", "y1"]].to_numpy(np.float32),
            confidence=g["conf"].to_numpy(np.float32),
            class_id=(g["cls"] == REFEREE).to_numpy(int) * 2,
            data={"class_name": g["cls"].to_numpy()},
        )
        ids = bank.update(d, warp)
        rows = pos[g.index].to_numpy()
        for n, v in ids.items():
            cols[n][rows] = v
    for n, v in cols.items():
        out[f"trk_{n}"] = v
    return out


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


def assemble_players(
    frames: pd.DataFrame,
    dets: pd.DataFrame,
    seg: np.ndarray,
    segs: pd.DataFrame,
    tracker: str,
    spec: CourtSpec,
    cfg: TrackRunConfig,
    *,
    do_stitch: bool,
    jersey: pd.DataFrame | None = None,
    feet_only: bool = False,
    foot_raise: float | None = None,
) -> pd.DataFrame:
    """Detections of the two teams on the court, with a track id (`stitched_id`), a team per
    track (`team_vote`), court position and box. Referees, off-court people and replay
    segments are dropped. `jersey`: readings of `cv.appearance` by detection row (visible,
    white, black), used instead of the whole-torso colour. `feet_only`: see overlay_flags.
    `foot_raise`: if given, hidden feet are estimated from the head (cv/hidden_feet.py) with
    this foot point, and those rows are flagged `feet_est`."""
    seg_of = pd.Series(seg, index=frames["frame"].to_numpy())
    people = dets[dets["cls"] != BALL].copy()
    people["seg_id"] = people["frame"].map(seg_of).fillna(-1).astype(int)
    if jersey is None:
        people["team"] = assign_team_labels(people, spec, cfg)
    else:
        j = jersey.reindex(people.index)
        player = (people["cls"] == PLAYER).to_numpy()
        cols = [c for c in ("black", "red") if c in j]
        dark = second_colour(j["white"][player], {c: j[c][player] for c in cols})
        lab, weight = teams_from_jersey(j["visible"], j["white"], j[dark])
        ref = (people["cls"] == REFEREE).to_numpy()
        people["team"] = np.where(ref, 2, lab)
        people["team_weight"] = np.where(ref, 0.3, weight)
    people["track_id"] = people[f"trk_{tracker}"]
    keep_segs = set(segs.loc[~segs["replay"], "seg_id"]) if len(segs) else set()
    people = people[people["seg_id"].isin(keep_segs) & (people["track_id"] >= 0)]
    if cfg.team_split_window:
        people = split_team_switches(people, cfg.team_split_window)
    if do_stitch:
        people = stitch(people, cfg.stitch)
    else:
        people["stitched_id"] = [
            f"{s}_{t}" for s, t in zip(people["seg_id"], people["track_id"], strict=True)
        ]
    people = people[people["stitched_id"].notna()]
    # overlays: drop boxes under the scorebug / logos; truncated boxes keep their identity but
    # lose their court position (box bottom != feet); short gaps get interpolated
    ov = scale_boxes(cfg.overlays, cfg.frame_size, cfg.overlay_ref_size)
    inside, trunc = overlay_flags(
        people[["x0", "y0", "x1", "y1"]].to_numpy(float), ov, cfg.frame_size, feet_only=feet_only
    )
    people = people[~inside].copy()
    hidden = trunc[~inside]
    people["feet_est"] = hidden
    people.loc[hidden, ["x", "y"]] = np.nan
    if foot_raise is not None and hidden.any():
        seen = ~hidden & people["x"].notna().to_numpy()
        boxes = people[["x0", "y0", "x1", "y1"]].to_numpy(float)
        k = height_factor(stack_h(frames, people.loc[seen, "frame"]), boxes[seen])
        h = stack_h(frames, people.loc[hidden, "frame"])
        people.loc[hidden, ["x", "y"]] = feet_from_head(h, boxes[hidden], k, foot_raise)
    # one team / class per entity by vote
    votes = people.groupby("stitched_id")["team"].agg(lambda s: int(s.mode().iloc[0]))
    people["team_vote"] = people["stitched_id"].map(votes)
    xy = people[["x", "y"]].to_numpy(float)
    people = people[np.isfinite(xy).all(axis=1)]
    people = people[on_court(people[["x", "y"]].to_numpy(float), spec, cfg.court_margin)]
    return people[people["team_vote"].isin([0, 1])]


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
    players = assemble_players(frames, dets, seg, segs, tracker, spec, cfg, do_stitch=do_stitch)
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
    seg_of = pd.Series(seg, index=frames["frame"].to_numpy())
    keep_segs = set(segs.loc[~segs["replay"], "seg_id"]) if len(segs) else set()
    in_game = frames[frames["frame"].map(seg_of).isin(keep_segs)]
    balls = dets[dets["cls"] == BALL]
    holders = smooth_holders(raw_holders(in_game, balls, boxes, cfg.ball), cfg.ball)
    return tf, holders


def segment_track_stats(tf: pd.DataFrame, frames: pd.DataFrame, seg: np.ndarray) -> pd.DataFrame:
    """Per camera segment: tracks (entities) seen and their median / mean duration (s)."""
    seg_of = pd.Series(seg, index=frames["frame"].to_numpy())
    d = tf.assign(seg_id=tf["frame"].map(seg_of))
    span = d.groupby(["seg_id", "entity_id"])["t"].agg(lambda s: s.max() - s.min())
    g = span.groupby(level=0)
    return pd.DataFrame(
        {"tracks": g.size(), "median_track_s": g.median(), "mean_track_s": g.mean()}
    ).reset_index()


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
