"""Camera segments and replay detection.

A *segment* is a continuous stretch of the main game camera: no cut, and a court mapping
(allowing short mapping drop-outs). Tracking identities live inside a segment.

Replays repeat live play, so their plays must not be counted twice. Two cues:
- the live scoreboard bug is hidden during NBB replays (score region no longer matches its
  usual look);
- replay frames are near-duplicates of frames shown shortly before (same footage, slowed).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SegmentConfig:
    cut_threshold: float = 0.5
    max_lost_s: float = 0.5  # mapping drop-outs bridged inside a segment
    min_len_s: float = 1.0  # shorter segments are dropped
    scoreboard_min: float = 0.6  # median scoreboard similarity below this -> scoreboard hidden
    dup_window_s: float = 90.0  # look this far back for duplicated footage
    dup_gap_s: float = 2.0  # ... but not at the frames just before the segment
    dup_threshold: float = 0.92  # thumbnail correlation counted as the same image
    dup_fraction: float = 0.5  # share of a segment's sampled frames that must be duplicates
    dup_samples: int = 12
    # Broadcasts that hide the scoreboard during replays (NBB) don't need the duplicate rule,
    # and it fires on static dead-ball views (free throws), so it can be switched off.
    use_duplicates: bool = True


def gray_patch(img: np.ndarray, box, size=(96, 12)) -> np.ndarray:
    """Normalized small grayscale patch (for the scoreboard region or a whole thumbnail)."""
    x0, y0, x1, y1 = (
        (int(v) for v in box) if box is not None else (0, 0, img.shape[1], img.shape[0])
    )
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    v = cv2.resize(g, size, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def thumbnail(img: np.ndarray) -> np.ndarray:
    return gray_patch(img, None, size=(48, 27))


def scoreboard_similarity(patches: np.ndarray) -> np.ndarray:
    """Correlation of each frame's scoreboard patch with the median patch of the run (the
    bug is on screen most of the time, so the median is what it looks like)."""
    if len(patches) == 0:
        return np.zeros(0)
    tpl = np.median(patches, axis=0)
    tpl = (tpl - tpl.mean()) / (np.linalg.norm(tpl - tpl.mean()) + 1e-6)
    return patches @ tpl


def split_segments(frames: pd.DataFrame, cfg: SegmentConfig) -> np.ndarray:
    """frames: frame, t, cut, how (sorted). -> seg_id per frame (-1 = not in a game segment)."""
    t = frames["t"].to_numpy(float)
    cut = frames["cut"].to_numpy(float) > cfg.cut_threshold
    mapped = (frames["how"] != "lost").to_numpy()
    seg = np.full(len(frames), -1)
    sid, start, last_ok = -1, None, None

    def close(end_idx):
        nonlocal sid
        if start is None or last_ok is None:
            return
        if t[last_ok] - t[start] >= cfg.min_len_s:
            sid += 1
            seg[start : last_ok + 1] = sid

    for i in range(len(frames)):
        if cut[i]:
            close(i)
            start, last_ok = None, None
        if mapped[i]:
            if start is None:
                start = i
            elif last_ok is not None and t[i] - t[last_ok] > cfg.max_lost_s:
                close(i)
                start = i
            last_ok = i
    close(len(frames))
    return seg


def flag_replays(
    frames: pd.DataFrame,
    seg: np.ndarray,
    sb_sim: np.ndarray,
    thumbs: np.ndarray,
    cfg: SegmentConfig,
) -> pd.DataFrame:
    """One row per segment with timing, scoreboard similarity, duplicate share and the
    replay decision."""
    t = frames["t"].to_numpy(float)
    rows = []
    for sid in sorted(set(seg[seg >= 0])):
        idx = np.flatnonzero(seg == sid)
        t0, t1 = t[idx[0]], t[idx[-1]]
        sb = float(np.median(sb_sim[idx]))
        past = np.flatnonzero((t >= t0 - cfg.dup_window_s) & (t < t0 - cfg.dup_gap_s))
        dup = 0.0
        if len(past):
            samp = idx[np.linspace(0, len(idx) - 1, min(cfg.dup_samples, len(idx))).astype(int)]
            best = (thumbs[samp] @ thumbs[past].T).max(axis=1)
            dup = float((best >= cfg.dup_threshold).mean())
        hidden = sb < cfg.scoreboard_min
        dupl = cfg.use_duplicates and dup >= cfg.dup_fraction
        rows.append(
            dict(
                seg_id=int(sid),
                start_frame=int(frames["frame"].iloc[idx[0]]),
                end_frame=int(frames["frame"].iloc[idx[-1]]),
                t0=t0,
                t1=t1,
                duration_s=t1 - t0,
                scoreboard=sb,
                dup_share=dup,
                replay=bool(hidden or dupl),
                replay_reason="+".join(
                    r for r, f in (("no_scoreboard", hidden), ("duplicate", dupl)) if f
                ),
            )
        )
    return pd.DataFrame(rows)
