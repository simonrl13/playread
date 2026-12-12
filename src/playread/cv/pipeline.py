"""Phase 2 baseline pipeline: video -> detections -> camera homography -> tracks -> teams ->
TrackingFrame (source="cv"), plus an annotated video and run statistics.

Pass 1 detects, tracks the camera and the players and collects torso colors. Teams are
clustered once over the whole clip. Pass 2 re-reads the video and draws the overlay.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv

from playread.config import load_yaml
from playread.court.homography import court_polylines, fit_homography, landmarks, project
from playread.court.spec import CourtSpec, get_spec
from playread.cv.camera import CameraConfig, CameraTracker
from playread.cv.detector import BALL, PLAYER, UltralyticsDetector
from playread.cv.shot_filter import cut_score, floor_ratio, hsv_hist
from playread.cv.teams import cluster_teams, torso_color, vote_per_track
from playread.tracking.project import feet_points, frame_rows, on_court, to_court, to_frame
from playread.tracking.tracker import PlayerTracker, TrackerConfig

TEAM_NAMES = {0: "team_light", 1: "team_dark", 2: "referee", -1: "unknown"}
TEAM_BGR = {0: (235, 235, 235), 1: (120, 40, 20), 2: (40, 40, 220), -1: (128, 128, 128)}


@dataclass
class BaselineConfig:
    weights: str
    imgsz: int
    conf_player: float
    conf_ball: float
    camera: CameraConfig
    tracker: TrackerConfig
    court_margin: float = 1.0
    cut_threshold: float = 0.5

    @classmethod
    def load(cls, name: str = "cv_baseline") -> BaselineConfig:
        d = load_yaml(name)
        cam = dict(d["camera"])
        cam["ignore_boxes"] = tuple(tuple(b) for b in cam.get("ignore_boxes", []))
        det = d["detector"]
        return cls(
            weights=det["weights"],
            imgsz=det["imgsz"],
            conf_player=det["conf_player"],
            conf_ball=det["conf_ball"],
            camera=CameraConfig(**cam),
            tracker=TrackerConfig(**d["tracker"]),
            court_margin=d.get("court_margin", 1.0),
        )


def load_calibration(path: Path, spec: CourtSpec) -> tuple[int, np.ndarray]:
    """Calibration JSON -> (frame, court->image H). Either hand points
    {frame, points: {landmark_name: [u, v]}} or a stored homography {frame, H} (a keyframe
    derived by camera tracking from a hand-calibrated one)."""
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    if "H" in c:
        return int(c["frame"]), np.asarray(c["H"], float)
    lm = landmarks(spec)
    names = list(c["points"])
    img = np.array([c["points"][n] for n in names], float)
    court = np.array([lm[n] for n in names], float)
    H, _ = fit_homography(img, court, ransac_px=50.0)  # few hand points: keep them all
    return int(c["frame"]), H


@dataclass
class FrameRecord:
    frame: int
    H: np.ndarray | None
    how: str
    cut: float
    floor: float
    players: sv.Detections
    ball_box: np.ndarray | None
    ball_conf: float | None
    colors: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))


def _read_frame(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    if not ok:
        raise ValueError(f"cannot read frame {idx}")
    return f


def pass1(
    video: Path, calibs: list[Path], spec: CourtSpec, cfg: BaselineConfig
) -> list[FrameRecord]:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    keys = []
    for c in calibs:
        idx, H = load_calibration(c, spec)
        keys.append((idx, _read_frame(cap, idx), H))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    det = UltralyticsDetector(
        cfg.weights, conf={PLAYER: cfg.conf_player, BALL: cfg.conf_ball}, imgsz=cfg.imgsz
    )
    cam = CameraTracker(cfg.camera, keys)
    trk = PlayerTracker(cfg.tracker, int(round(fps)))
    recs, prev_hist, i = [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        d = det.detect(frame)
        names = d.data["class_name"]
        players, balls = d[names == PLAYER], d[names == BALL]
        hist = hsv_hist(frame)
        cut = cut_score(prev_hist, hist)
        prev_hist = hist
        if cut > cfg.cut_threshold:
            trk.reset()
        H, how = cam.update(frame, players.xyxy if len(players) else None)
        players = trk.update(players)
        b = int(np.argmax(balls.confidence)) if len(balls) else None
        recs.append(
            FrameRecord(
                frame=i,
                H=H,
                how=how,
                cut=cut,
                floor=floor_ratio(frame),
                players=players,
                ball_box=balls.xyxy[b : b + 1] if b is not None else None,
                ball_conf=float(balls.confidence[b]) if b is not None else None,
                colors=np.array([torso_color(frame, bx) for bx in players.xyxy]).reshape(-1, 3),
            )
        )
        i += 1
    cap.release()
    return recs


def assign_teams(recs: list[FrameRecord], spec: CourtSpec, margin: float = 0.5) -> dict[int, int]:
    """Cluster torso colors of people standing ON the court in calibrated frames (crowd and
    bench would swamp the clusters), majority vote per track id."""
    tids, cols = [], []
    for r in recs:
        if r.H is None or not len(r.players) or r.players.tracker_id is None:
            continue
        keep = on_court(to_court(r.H, feet_points(r.players.xyxy)), spec, margin)
        tids.append(r.players.tracker_id[keep])
        cols.append(r.colors[keep])
    if not tids:
        return {}
    tids, cols = np.concatenate(tids), np.concatenate(cols)
    return vote_per_track(tids, cluster_teams(cols))


def tracking_frame(
    recs: list[FrameRecord], teams: dict[int, int], spec: CourtSpec, cfg: BaselineConfig,
    game_id: str, fps: float,
) -> pd.DataFrame:  # fmt: skip
    rows = []
    for r in recs:
        if r.H is None:
            continue
        p = r.players
        tid = p.tracker_id if p.tracker_id is not None else np.array([], int)
        team = [TEAM_NAMES[teams.get(int(t), -1)] for t in tid]
        keep = np.array([n not in ("referee",) for n in team], bool)
        rows += frame_rows(
            game_id=game_id,
            frame=r.frame,
            t=r.frame / fps,
            H_court_to_img=r.H,
            track_ids=tid[keep] if len(tid) else tid,
            boxes=p.xyxy[keep] if len(tid) else np.empty((0, 4)),
            team_ids=[t for t, k in zip(team, keep, strict=True) if k],
            conf=p.confidence[keep] if len(tid) else np.array([]),
            spec=spec,
            ball_box=r.ball_box,
            ball_conf=r.ball_conf,
            margin=cfg.court_margin,
        )
    return to_frame(rows)


def render_annotated(
    video: Path, recs: list[FrameRecord], teams: dict[int, int], spec: CourtSpec, out: Path
) -> Path:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    lines = court_polylines(spec)
    for r in recs:
        ok, f = cap.read()
        if not ok:
            break
        if r.H is not None:
            for pl in lines:
                cv2.polylines(
                    f, [project(r.H, pl).astype(np.int32)], False, (0, 255, 0), 1, cv2.LINE_AA
                )
        p = r.players
        if p.tracker_id is not None:
            for (x0, y0, x1, y1), t in zip(p.xyxy.astype(int), p.tracker_id, strict=True):
                team = teams.get(int(t), -1)
                cv2.rectangle(f, (x0, y0), (x1, y1), TEAM_BGR[team], 2)
                cv2.putText(f, str(int(t)), (x0, y0 - 4), 0, 0.5, TEAM_BGR[team], 2)
        if r.ball_box is not None:
            x0, y0, x1, y1 = r.ball_box[0].astype(int)
            cv2.circle(f, ((x0 + x1) // 2, (y0 + y1) // 2), max(8, (x1 - x0)), (0, 165, 255), 2)
        status = {"key": "calibrated (keyframe match)", "chain": "calibrated (chained)",
                  "lost": "NOT CALIBRATED - other camera / replay / close-up"}[r.how]  # fmt: skip
        color = (0, 200, 0) if r.how != "lost" else (0, 0, 255)
        cv2.rectangle(f, (0, 0), (560, 26), (0, 0, 0), -1)
        cv2.putText(f, f"frame {r.frame}  {status}", (6, 18), 0, 0.55, color, 1, cv2.LINE_AA)
        vw.write(f)
    vw.release()
    cap.release()
    return out


def run_stats(
    recs: list[FrameRecord], trk: pd.DataFrame, teams: dict[int, int], cut_threshold: float
) -> dict:
    how = pd.Series([r.how for r in recs])
    cal = [r for r in recs if r.H is not None]
    n_players = np.array([len(r.players) for r in cal])
    ball = np.array([r.ball_box is not None for r in cal])
    segs, run = [], 0
    for r in recs:  # contiguous calibrated segments
        if r.H is not None:
            run += 1
        elif run:
            segs.append(run)
            run = 0
    if run:
        segs.append(run)
    on = trk[trk["entity_id"] != "ball"]
    per_frame = on.groupby("frame").size()
    track_len = on.groupby("entity_id").size()
    return {
        "frames": len(recs),
        "calibrated_share": float(len(cal) / len(recs)) if recs else 0.0,
        "how": how.value_counts().to_dict(),
        "cuts_detected": int(sum(r.cut > cut_threshold for r in recs)),
        "calibrated_segments": len(segs),
        "longest_segment_frames": int(max(segs)) if segs else 0,
        "person_dets_per_calibrated_frame_median": float(np.median(n_players)) if len(cal) else 0,
        "on_court_players_per_frame_median": float(per_frame.median()) if len(per_frame) else 0,
        "on_court_players_per_frame_p10_p90": [float(per_frame.quantile(q)) for q in (0.1, 0.9)]
        if len(per_frame)
        else [],  # fmt: skip
        "ball_detected_share_calibrated": float(ball.mean()) if len(ball) else 0.0,
        "ball_on_court_points": int((trk["entity_id"] == "ball").sum()),
        "track_ids_on_court": int(track_len.size),
        "track_length_median_frames": float(track_len.median()) if len(track_len) else 0,
        "team_counts": pd.Series(list(teams.values())).map(TEAM_NAMES).value_counts().to_dict(),
    }


def get(spec_name: str) -> CourtSpec:
    return get_spec(spec_name)
