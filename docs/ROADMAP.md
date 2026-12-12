# Roadmap — playread

Target: a working opponent scouting report + demo video by **mid-January 2027**
(~5 weeks from 10 Dec 2026). Then outreach to Unifacisa and a LinkedIn post.
If the CV front end runs late, ship with what works — a 70%-right report before a real game
beats a perfect one after.

---

## Phase 0 — Foundation (days 1–2)
- [x] `uv` project, ruff, pytest, pre-commit; CI (GitHub Actions: lint + tests — not run yet, no remote)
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
- [ ] Roboflow datasets (needs `ROBOFLOW_API_KEY`) + NBB labelling (plan in PHASE2_BASELINE.md)
- [ ] Shot filter: keep wide game-camera frames only (start heuristic: court-color ratio +
      keypoint count; upgrade to small classifier if needed). Metric: precision/recall on ~300 frames.
- [ ] Detection: fine-tune YOLO26 on player/ball/ref/rim. Metric: mAP50 on held-out set
      (include NBB frames you labeled yourself — ~150 frames is enough to start).
- [ ] Tracking: ByteTrack via supervision. Metric: ID switches per minute on a labeled clip.
- [ ] Team clustering: crop embeddings (SigLIP or similar) → UMAP → k-means(2); refs separate.
      Metric: % correct on labeled crops.
- [ ] Court keypoints: YOLO26-pose on `basketball-court-detection-2` (33 points) + homography per
      frame with RANSAC + temporal smoothing. **FIBA vs NBA lines differ** — map keypoints to the
      FIBA spec for NBB. Metric: reprojection error (meters) on held-out frames.
- [ ] Projection: feet point of each box → court coords → TrackingFrame (`source="cv"`)
- [ ] Jersey OCR (stretch): only if ID switches make the plays layer unusable.

**Done when:** a 2-minute NBB clip → TrackingFrame → the Phase 0 animator shows a plausible
top-down replay, and every metric above is in RESULTS.md.

## Phase 3 — NBB opponent report (week 4–5)
- [ ] Pick Unifacisa's next opponent; collect their last 3–4 games (NBB YouTube, personal use)
- [ ] Run pipeline → screens/PnRs → coverage per opponent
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
- Use Synergy play-type tags/timestamps as weak labels (if the club shares access)
- Set recognition (Horns, Spain PnR, Floppy…) via trajectory clustering (DTW)
- Swap detector to a permissive license before any commercial use (see CLAUDE.md)
- Simple web app: upload games → report
