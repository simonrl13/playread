# Roadmap — playread

Target: a working opponent scouting report + demo video by **mid-January 2027**
(~5 weeks from 10 Dec 2026). Then outreach to Unifacisa and a LinkedIn post.
If the CV front end runs late, ship with what works — a 70%-right report before a real game
beats a perfect one after.

---

## Phase 0 — Foundation (days 1–2)
- [x] `uv` project, ruff, pytest, pre-commit; CI (GitHub Actions: lint + tests on every push;
      the CV tests are skipped there because the `cv` extra isn't installed)
- [x] `court/`: `CourtSpec` (FIBA, NBA) + `draw_court(ax, spec)` with matplotlib
- [x] `data/schema.py`: TrackingFrame columns + validation function
- [x] `data/sportvu.py`: load one SportVU game (7z JSON) → TrackingFrame (feet → meters, center origin)
- [x] `report/animate.py`: animate one possession top-down → mp4/gif

**Done when:** `python scripts/animate_possession.py --game <id> --event <n>` produces a correct
top-down animation, and schema validation passes on a full game.

## Phase 1 — Plays layer on clean data (week 1–2)
- [x] Possession splitting (SportVU play-by-play → Possession table, aligned to frames)
- [x] Attack-direction normalization: offense always attacks +x; left/right from the offense's view
- [x] Possession classification by "defense set" (all 5 back, inside arc + margin, slow, 1 s):
      transition / early_offense / halfcourt / backcourt (`configs/possessions.yaml`); transition
      rate per team
- [x] Defender matching per frame (Hungarian assignment on distance, smoothed over time)
- [x] Screen detection → table of screens (t0, S, BH, P, side/middle), non-transition possessions only
- [x] PnR filter (screen on the ball handler), tagged with possession type
- [ ] Coverage classifier v1: rules from CLAUDE.md, thresholds in `configs/coverage.yaml`
- [x] Labeling tool (local browser page, `scripts/label.py`): possessions mode (type, defense
      set, ball screens) + PnR mode (real?, coverage, outcome + shot zone)
- [ ] Label ~100 possessions + ~100 PnRs (Simon)
- [ ] Evaluate (`scripts/eval_labels.py`): possession accuracy, defense-set timing, ball-screen
      recall/precision, PnR precision; coverage confusion matrix + accuracy → `docs/RESULTS.md`
- [ ] Team summary: coverage % per team, per ball handler, by court side

**Done when:** coverage accuracy on hand labels is reported (aim ≥ 75% on switch/drop/hedge/blitz),
and a per-team coverage summary table exists for a few NBA teams.

## Phase 2 — CV front end (week 2–4)
Each step outputs something visual + one number.
Started in parallel with Phase 1 labelling on 2026-12-12 (Simon's call: CV on NBB video is the
riskiest part). Baseline without training: see `docs/PHASE2_BASELINE.md`.
- [x] Baseline skeleton: `cv/detector.py` (only ultralytics import), camera tracking from a
      hand-calibrated keyframe, SORT-style tracker, team colors, projection → TrackingFrame
      (`source="cv"`), annotated clip + top-down replay on an NBB clip
- [x] Roboflow public datasets downloaded (`scripts/fetch_roboflow.py`): court keypoints
      (33 pts, NBA lines) and player/ball/referee/rim detection; both CC BY 4.0
- [ ] **NBB games, split strictly by game** (decided 2026-12-12):
      train = g1 Unifacisa x Brasília (`Yft3KKokLs4`), g2 Mogi x Unifacisa (`LntNlvW63Go`);
      test = g3 Pato x Franca (`LvMn-P21CHA`), g4 Corinthians x Unifacisa (`xPZIs_WIeso`).
      Test games are never used for training or tuning.
- [ ] **Labelling in rounds** (CVAT local, see `docs/LABELLING_CVAT.md`):
      round 1 = g1, ~80 box frames + ~60 FIBA keypoint frames, pre-labelled → Simon corrects →
      retrain → per-class errors → decide round 2. Tracking clip + shot-type labels: test games only.
      Status 2026-12-12: round-1 pre-labels loaded in CVAT (tasks r1-g1-boxes, r1-g1-keypoints).
      Status 2026-12-13: validation task from g2 (Mogi's arena, cross-arena) loaded: val-g2-boxes
      (20 frames) + val-g2-keypoints (15 frames), corrected after round 1. No retraining until
      both round-1 jobs are marked completed.
- [ ] Shot filter: keep wide game-camera frames only, with **explicit replay detection** (replays
      repeat live play: de-duplicate plays). Metric: precision/recall on ~300 frames (test games).
      Status 2026-12-13: built (`cv/segments.py`): camera segments + replay flag (scoreboard hidden;
      duplicate-footage rule off for NBB); replay segments are dropped before plays. Not measured.
- [ ] Detection: fine-tune YOLO26 on player/ball/ref/rim. Metric: mAP50 on held-out set
      (include NBB frames you labeled yourself — ~150 frames is enough to start).
- [ ] Tracking (offline). **Target: stable IDs within one camera segment for 5–10 s (a PnR
      window)** — not across cuts or whole possessions. Split at cuts first; compare BoT-SORT with
      camera-motion compensation vs ByteTrack with a longer buffer; then stitch tracklets within a
      segment (position + velocity + team colour) and interpolate short gaps.
      Metric: % of detected PnR windows (5 s) where BH, S, BHD, SD each keep one ID throughout
      (plus ID switches/min on the test-game clip). Jersey OCR / cross-cut identity: out of scope.
      Status 2026-12-13: built and compared on g1 (RESULTS notes): BoT-SORT + LK-flow CMC +
      stitching is best (529 tracks / 15 min, median 6.7 s). PnR metric blocked: 0–1 PnRs
      detected on CV output (occlusion at the screen, ball found in 18% of frames) → revisit
      after the round-1 retrain; proxy meanwhile = stable ids per 5 s window.
      Status 2026-12-15: MOT harness built (`tracking/mot_eval.py`, `scripts/eval_tracking.py`:
      MOTA, IDF1, ID switches/min, fragmentations from a CVAT MOT 1.1 export vs the cached
      tracker ids). Waiting for the labelled test-game clip. Stitching benchmarked on
      simulated tracks from SportVU (`scripts/bench_stitch.py`, synthetic; RESULTS notes).
- [ ] Ball → **ball holder**: nearest player when the ball is low / near a player, interpolate
      across missed detections, air position = unknown. Metric: ball-holder accuracy (not raw
      ball detection %).
      Status 2026-12-13: built (`tracking/ball.py`); held 37% / air 5% / unknown 58% on g1. Not
      measured (needs labels).
- [ ] Team clustering: crop embeddings (SigLIP or similar) → UMAP → k-means(2); refs separate.
      Metric: % correct on labeled crops.
- [ ] Court keypoints: YOLO26-pose on `basketball-court-detection-2` (33 points) + homography per
      frame with RANSAC + temporal smoothing. **FIBA vs NBA lines differ** — map keypoints to the
      FIBA spec for NBB. Metric: reprojection error (meters) on held-out frames.
      Status 2026-12-15: `court_kp_v1` trained on the public set only (NBA courts): 0.098 m
      median court error on its test split. The 33 points are mapped to our landmarks
      (`court/keypoints.py`), FIBA positions for NBB; RANSAC + plausibility check + smoothing
      per segment. On NBB it fits 90% of g2 frames but 26% of g1 (Unifacisa court looks
      different) → fine-tune on the round-1 NBB keypoint labels, then measure on held-out NBB
      frames. `scripts/kp_calibrate.py` re-calibrates a cached run (g2 done, RESULTS notes).
      Status 2026-12-16: fine-tuned on 112 automatically labelled g1 frames: 0.23 m median
      court error, fit on 21/21 hand-labelled g1 test frames. One arena only.
      Status 2026-12-17: g1 re-mapped (96.6% of live frames, less jumpy). Second arena (g2,
      Mogi, 15 hand-labelled frames): 0.30 m, fit 15/15, with 3 frames above 0.5 m.
- [ ] Projection: feet point of each box → court coords → TrackingFrame (`source="cv"`)
      Status 2026-12-17: position error at the feet 0.66 m median, 0.30 m with the opt-in
      `--foot-raise` correction (g1 only). First output on it: spacing (`plays/spacing.py`).
- [ ] Jersey OCR (stretch): only if ID switches make the plays layer unusable.

**Done when:** a 2-minute NBB clip → TrackingFrame → the Phase 0 animator shows a plausible
top-down replay, and every metric above is in RESULTS.md.

## Phase 2b — Video PnRs, human in the loop (decided 2026-12-14)
Fully automatic PnR detection on broadcast video found 7 PnRs in 80 live minutes (SportVU:
~40–50 per game). **Product design: recall-first candidate detection + human confirmation**,
coverage only on confirmed PnRs (README, "Product design"). Later: the club's Synergy PnR
clips as the candidate source instead.
- [x] Recall-first candidates (`plays/candidates.py`): BH + S + a nearby defender, partial
      information allowed; thresholds in `configs/video_pnr.yaml`
- [x] Confirm mode (`scripts/video_pnr.py confirm`): clip, yes / no / unclear (+ coverage), time
      per decision logged
- [x] Coverage classifier works with partial info: BH, S, BHD, SD only; `unclear` when a role is
      missing > 30% of the window
- [x] Game clock from the scorebug (live segments, game time), used to map hand-marked PnRs
- [ ] Ground truth: Simon marks every real PnR in g2 3P (10 game minutes) by game clock
- [ ] Metrics: candidate precision / recall vs ground truth; strict-pipeline recall + funnel
      (where real PnRs are lost); confirmation minutes per game
- [ ] Unbiased detector validation (blank task val-g2-boxes-blank, labelled from scratch)
- [ ] Court keypoint model (round-1 keypoint jobs) → re-run, re-measure the funnel

**Done when:** candidate recall ≥ 90% on the g2 3P ground truth at a confirmation cost Simon
accepts (target ≤ 15 min per game), all numbers in RESULTS.md.

## Phase 2c — Playbook from video (approved 2026-12-17, comes before Phase 3)
Reconstruct the plays Unifacisa runs in g1 and show them top-down, with the play's name and key
moments appearing as they happen. **One arena** (say so in every output) unless the Mogi court
test supports adding g2. Rules and automatic labels first; Simon only watches clips (half speed,
one key per answer, resumable), never places points. Names are standard basketball names, not
the team's own calls.
- [ ] **M1 tracking (gate met 2026-12-18 on three home games, one arena: 45 usable after the 2026-12-24 end fix, 30 needed; clip review: 0.9 id jumps per possession, ball holder 94%):** player ids that last a possession, ball holder. First damage clean SportVU
      tracking until the play detectors break, to get a measured target. Metric: id jumps per
      possession, ball-holder accuracy (30 clips, Simon), usable possessions (at least 4
      attackers tracked and ball holder known for at least 80% of the time).
      **Gate: at least 30 usable Unifacisa half-court possessions**, else stop and report.
- [ ] **M2 possessions (built 2026-12-17, points add up to 73–59; clip review: team 30/30, boundaries 17/30 before the 2026-12-24 end fix; count vs box score unchecked):** start, end, attacking team, points, from the shot clock and score on
      the scorebug plus the basket attacked. Metric: points add up to the final score; number of
      possessions vs the official box score; boundaries checked in the M1 clips.
- [ ] **Stop: Simon's go/no-go on M1 + M2.** ← here (no-go 2026-12-23 until the end fix; re-checked automatically 2026-12-24). Clip review: docs/CLIP_REVIEW.md
- [x] **M3 building blocks:** screens, pick-and-rolls, handoffs, cuts, isolations. Metric:
      precision / recall within 1 s on 30 hand-tapped possessions (10 tune, 20 test; go
      2026-12-24, scoring pre-registered in RESULTS.md, tapping: docs/TAPPING.md). Measured
      2026-12-29: test F1 0.34 (P 0.42, R 0.29) on all 20, 0.64 on the 5 usable ones; low
      recall, see RESULTS.md. That test set is spent. Tracking at screens improved (gap
      recovery); a fresh pre-registered set of 20 from games A and B is scored once after
      tapping. **M4 waits for that score.**
- [ ] **M4 play names** from formation + order of actions: Horns, Spain pick-and-roll, high
      pick-and-roll, side pick-and-roll, pick-and-pop, handoff action, floppy / off-ball screens,
      post-up, isolation, give-and-go / cut, 5-out motion, other, can't tell. Metric: agreement
      on the 20 test possessions vs always guessing the most common name.
- [ ] **M5 animation:** name, key moments, passes and outcome on a top-down court; guessed
      positions drawn as guesses; no footage. Metric: share of shown labels that are right.

**Done when:** a named, animated set of plays from g1 exists, with every number in RESULTS.md.

## Phase 3 — NBB opponent report (after Phase 2c; the mid-January date may slip)
- [ ] Pick Unifacisa's next opponent; collect their last 3–4 games (NBB YouTube, personal use)
- [ ] Run pipeline → PnR candidates → confirm → coverage per opponent
- [ ] Hand-check a sample of 30 PnRs → report real accuracy on NBB footage
- [ ] Report (HTML → PDF, Portuguese): coverage mix, by ball handler, by side, 3–5 top-down
      diagrams of their most common actions, short "how to attack it" notes
- [ ] Demo video: broadcast clip side by side with the top-down replay (30–45 s)

**Done when:** a 3–4 page PDF report exists for one real upcoming opponent.

## Phase 4 — Ship (week 5–6)
- [ ] README with GIF, architecture diagram, RESULTS table, limitations
- [ ] Résumé line (numbers from RESULTS.md only)
- [ ] LinkedIn post with the demo video
- [ ] Outreach to Unifacisa with the report

## Later (only if a club is interested)
- Use club's own wide-angle footage instead of broadcast
- Use Synergy play-type tags/timestamps as weak labels (if the club shares access); Synergy PnR
  clips as the candidate source for confirmation (Phase 2b)
- Set recognition across games via trajectory clustering (DTW); one game first, Phase 2c
- Swap detector to a permissive license before any commercial use (see CLAUDE.md)
- Simple web app: upload games → report
