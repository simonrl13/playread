# Phase 2 baseline: CV on NBB video (2026-12-12)

No training yet. These are observations, not RESULTS.md metrics (no ground truth).

**Setup:**
- **Clip:** 90 s (30 fps, 720p) from the NBB CAIXA condensed game *Unifacisa 73x59 CAIXA/Brasília*
  (2026/27), video 2:15–3:45. Stored under `data/raw/video/` for analysis only, never committed.
- **Detector:** YOLO26-L, COCO-pretrained (`person`, `sports ball`), run at 1280 px.
- **Court mapping:** 1 hand-calibrated keyframe, with 8 landmarks read off a zoomed frame. Each later
  frame is located by ORB feature matching against that keyframe, chained frame-to-frame in between
  (`cv/camera.py`). This stands in for the court-keypoint model until the Roboflow dataset is available.
- **Tracking:** SORT-style IoU tracker (`tracking/tracker.py`). Team colors: k-means(3) on the torso
  color of people standing on the court.
- **How to run:** `uv run python scripts/cv_baseline.py --video ... --calib ... --out data/interim/cv/<id>`
  writes `annotated.mp4`, `topdown.gif`, `tracking.parquet` (TrackingFrame, `source="cv"`) and
  `stats.json`.

## Run summary (`stats.json`)

| | |
|---|---|
| Frames with a court mapping | 76.7% (keyframe match 313, chained 1758, lost 629) |
| Camera cuts detected | 10, giving 8 mapped segments; longest 443 frames (14.8 s) |
| Person detections per mapped frame (median) | 17 (crowd, bench, referees included) |
| People on court per frame (median, p10–p90) | 9 (5–12); 10 players + 3 referees are on the floor |
| Ball detected (mapped frames) | 22.7% |
| Track ids on court in 90 s | 388, median track length 18.5 frames (0.6 s) |

## What breaks, worst first

1. **Player identity (ID switches).** 388 ids for about 13 people in 90 s:
   - Every camera cut resets the tracker (by design: identities don't survive cuts).
   - Within a shot, the IoU tracker loses players in crowded screens and post-ups.
   - The plays layer needs continuous identities over a possession, so this is the biggest gap.
     Next steps: ByteTrack/BoT-SORT with appearance features, then re-linking tracks after cuts
     by team, position and (stretch) jersey number.
2. **Ball:** found in only 23% of frames. COCO "sports ball" isn't trained on a basketball at
   720p. Motion blur and the ball in a hand make it worse.
   - The ball's floor position is also wrong whenever it's in the air (no height), so the top-down
     ball trail jumps.
   - The PnR layer needs to know who has the ball, and that needs a fine-tuned ball class plus
     interpolation.
3. **Court mapping without keypoints:**
   - Overlay error on calibrated frames looks like about 0.5–1 m. The one held-out check point was
     47 px off (about 0.7 m).
   - Chained frames drift.
   - After a cut, recovery depends on matching the single keyframe. That works for this arena's
     main camera but would need a keyframe per arena and camera.
   - A court-keypoint model removes the hand step and the drift.
4. **FIBA vs NBA lines:**
   - The Roboflow keypoint set (33 points) is drawn on NBA courts.
   - Key width, free-throw distance and center circle are almost the same (4.88 vs 4.90 m,
     5.79 vs 5.80 m).
   - The 3-point arc (7.24 vs 6.75 m) and court size (28.65 × 15.24 vs 28 × 15 m) differ, so
     arc and corner keypoints are off by up to about 0.5 m on an NBB floor.
   - The fix is to map keypoints by name onto `court/homography.landmarks(FIBA)` and label FIBA
     arc points on NBB frames.
5. **Camera cuts and other cameras:**
   - The clip has close-ups, a baseline camera, replays and bench shots.
   - All of them were correctly left unmapped ("NOT CALIBRATED" in the video).
   - But replays repeat live play, so a replay that happened to match the keyframe would be counted
     twice. A shot classifier should flag replays explicitly; they usually start with a graphic
     wipe.
6. **Who's on court vs everyone else:** COCO "person" also catches crowd, bench and coaches.
   - The court-projection filter (feet more than 1 m off the floor are dropped) removes most of them.
   - People sitting at the sideline and the 3 referees remain.
   - A fine-tuned detector with player / referee classes fixes this.
7. **Team colors:** better after restricting to people on the court, but referees (red shirts) are
   sometimes put in the dark team. The roadmap's crop embeddings + k-means should fix this; it
   needs a referee class from the detector.
8. **Broadcast overlays:** the scoreboard and channel logo are static. They're masked for camera
   tracking. The scoreboard covers the near sideline, so players near it get cut off.

## Phase 2 labelling plan

Principles:
- The baseline pre-labels everything; you only correct.
- Frames come from **4 NBB games in at least 3 different arenas** (floor colors and camera
  positions vary): 2 Unifacisa home games plus 2 away games, ideally against the next opponent.
- Each game is split into train / val / test by **game** to avoid leakage. Test frames get no
  pre-labels from a model trained on them.
- **Tool: CVAT running locally in Docker** (Docker is already installed). It imports YOLO / COCO
  pre-labels and keeps NBB footage on your machine. Roboflow Annotate is quicker to set up but
  uploads frames to a third-party cloud; that's your call, given the footage rights.

| What | Frames | Pre-label from | Your job | Est. time |
|---|---|---|---|---|
| Shot filter (game view / replay / close-up / other) | 300 (75 per game, sampled evenly) | baseline "calibrated" flag + cut detector | press a key per frame | ~15 min |
| Detection: player, referee, ball, rim | 200 (50 per game; extra frames with the ball visible) | YOLO26 COCO boxes (person → player, sports ball → ball) | delete crowd/bench boxes, relabel referees, add missed balls, draw rims | ~1 min/frame → **3–4 h** |
| Court keypoints (FIBA landmarks, ~20 visible per frame) | 120 (30 per game, wide + zoomed views) | camera tracker from 1 hand-calibrated keyframe per game; later the fine-tuned keypoint model | drag the points that are off; especially the 3-point arc / corners | ~1.5 min/frame → **3 h** |
| Tracking (ID-switch metric) | one 30 s clip at 5 fps = 150 frames, about 10 players | baseline tracks | fix ID switches and missed boxes | **~1 h** |
| Team clustering check | 300 player crops | k-means clusters | flip wrong ones | ~15 min |
| Jersey OCR | — | — | skip unless ID switches stay unusable | — |

**Total: about 8–9 hours, spread over sessions.**

**Order:**
- **Detection first:** it unblocks ball, referees and better tracking.
- **Then keypoints:** this is where FIBA-specific labels matter most.
- **Then the tracking clip:** it's the eval set, so it's labelled last, on held-out games.

Public data for bulk pre-training (Roboflow Universe, needs a free API key in `.env`):
- `basketball-court-detection-2` for keypoints.
- A player/ball detection set.

NBB frames are then the fine-tune and test set.

**Blocked on you:**
- A Roboflow API key in `.env` (`ROBOFLOW_API_KEY=`) for the public datasets.
- Which 4 NBB games to use.
