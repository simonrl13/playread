# Overnight report — 2026-12-15

Branch `overnight/2026-12-15-court-keypoints`, 12 commits on top of `master` (f9e6f34). Nothing
was merged, deployed or published. No paid compute and no new dependencies. One file was
downloaded: the official `yolo26m-pose.pt` base weights from the Ultralytics GitHub release
(free, the same source as `yolo26m.pt`, now listed in SECURITY.md).

## 1. "Failing CI on master": nothing is failing

- `gh run list`: the last 18 runs on master all **pass**. The only failure is run 48606125093
  (2026-12-10, commit "report: top-down possession animator"). It failed in 5 s with
  ``Unable to resolve action `astral-sh/setup-uv@v10` ``: that action version didn't exist.
  The workflow already pins setup-uv to a SHA (v10.4.2), and every run since then is green.
- Local run of the CI steps: `uv sync --locked`, `ruff check`, `ruff format --check` and
  `pytest` all pass. `pre-commit run --all-files` passes.
- I changed nothing to "fix" CI and weakened no test.
- **A real gap, not a failure:** CI installs without the `cv` extra, so every CV test file
  is skipped (`pytest.importorskip("cv2")`). CI never runs the CV code. See Decisions.
- Side effect, already undone: the plain `uv sync --locked` removed the `cv` packages from
  your local `.venv`. I re-ran `uv sync --locked --extra cv` and checked that torch 2.11
  (cu128, CUDA available) and ultralytics 8.4.233 work again, at the same versions as the
  lock.

## 2. Work done (next roadmap step after Phase 0)

The Phase 1 open items all need your labels (possessions, PnRs, coverage), so I took the
Phase 2 / 2b items that need no input from you. Every number below is in `docs/RESULTS.md`.

**Court keypoints → homography** (ROADMAP "Court keypoints", Phase 2b "court keypoint model →
re-run")
- `court/keypoints.py`: what each of the 33 points of `basketball-court-detection-2` means.
  The export doesn't document them. I read the layout from the template positions of
  invisible points, then checked it on all 850 labelled frames. Every point lands within
  ~0.1 m of its NBA landmark. Rims and four sideline points are left out of the fit. Each
  point maps to the FIBA position for NBB, including the FIBA 3-pt joins and top.
  Also new: RANSAC fit, a check for collinear points, error in meters, temporal smoothing
  per camera segment, and a plausibility check that rejects mirrored or folded fits.
- **Trained `court_kp_v1`** (YOLO26m-pose) locally on the RTX 5050: 576 px, 220 epochs,
  hard-capped at 1.75 h. The first try at batch 16 spilled GPU memory (3.4 s/it), so I
  stopped it and restarted at batch 8. Checkpoints and `results.csv` are in
  `models/runs/court_kp_v1/` (gitignored).
- **Measured on the public test split** (116 NBA frames, never used for any choice):
  - median court error **0.098 m** per frame (mean 0.114, p90 0.148);
  - 98.3% of frames under 0.5 m;
  - homography found on 99.1% of frames;
  - label noise floor 0.048 m.

  **This is an NBA public-data number, not NBB.**
- **NBB, training games only, descriptive.** The test games g3/g4 were not touched. Over 200
  random frames per game:
  - **g2 (Mogi arena):** the model fits 90% of frames.
    - On **right-basket views** it disagrees with the camera tracker by a median of 6.4 m.
      The overlays show the keypoint lines on the painted lines and the camera tracker's lines
      in the wrong place. That supports STATUS.md's suspicion that g2's right half, reached
      only by chaining, is wrong. This is my eye check, not a measurement.
    - On left views the two agree within a median of 1.3 m.
  - **g1 (Unifacisa arena):** only a 26% fit rate. The light wood and blue-painted key look
    unlike the NBA training data, so it needs NBB labels.
- `scripts/kp_calibrate.py` re-calibrates a cached run with the model, and
  `scripts/cv_track.py` then runs unchanged on the result. **g2 full game re-run:**
  - keypoint homography on 94.1% of frames;
  - windows with ≥ 8 stable ids: 3.6% → 7.3%;
  - more camera segments (73 → 163), so tracks are shorter (median 7.3 → 5.6 s);
  - strict PnRs: 2 → 0, too few to mean anything.

  Output is in `data/interim/cv/LntNlvW63Go/full_kp1/`.

**Tracking evaluation harness** (ROADMAP "Tracking", metric "ID switches/min")
- `tracking/mot_eval.py`: CLEAR-MOT (MOTA, MOTP, ID switches, fragmentations) and IDF1, in
  numpy/scipy, with no new dependency. Unit tests use hand-computed cases.
- `scripts/eval_tracking.py` reads a CVAT **MOT 1.1** export and scores every tracker
  column of a run's detection cache. It's ready for the labelled test-game clip. Smoke-tested
  by scoring ByteTrack against itself: MOTA = IDF1 = 1.
- `scripts/bench_stitch.py` is a **synthetic** stitching benchmark: SportVU ground truth with
  simulated CV failures. Stitching raises IDF1 from 0.77 to 0.95 (30% occlusion misses) and
  from 0.70 to 0.92 (60%). Use it as a tuning and regression bench, not as a résumé number.

**Docs:** RESULTS.md (table row + notes), a README "Results" section listing only measured
numbers, ROADMAP status lines (and the stale "CI not run yet" note), SECURITY.md (pose
weights).

## 3. Test / lint results

At the last commit, with the `cv` extra installed: `ruff check` clean, `ruff format --check`
clean (124 files), **193 passed** (164 before tonight). Pre-commit hooks passed on every
commit and none were skipped. CI on this PR runs the no-`cv` configuration; check its status
on the PR.

## 4. Unfinished

- **NBB homography error in meters:** needs NBB keypoint labels (your round-1 CVAT keypoint
  jobs). The next step after those is to fine-tune `court_kp_v1` on them, which is likely to
  fix g1.
- **Tracker ID switches/min on NBB:** needs the labelled tracking clip. Only the harness is
  ready.
- **PnR funnel re-measure:** `data/labels/g2/video_pnr_gt_3P.txt` is still the empty
  template.
- g1 was not re-calibrated (26% fit rate isn't usable). Video PnR candidates were not re-run
  on `full_kp1`.

## 5. Decisions for Simon

1. **CV code in CI.**
   - (a) Add a CI job with `uv sync --extra cv`. It's free on a public repo but downloads
     torch (several GB, slower).
   - (b) Move `opencv-python-headless` + `supervision` into a light extra so CI can run the
     CV tests without torch. That's a dependency change, so it's your call.
   - (c) Keep the current setup.

   Proposal for (b): `opencv-python-headless>=4.10` (Apache-2.0) and `supervision>=0.25`
   (MIT, already locked); alternative: run CV tests only locally.
2. **Keypoint layout for NBB labels.** The CVAT skeleton uses our FIBA landmark names, and
   the 33-point model has no slots for the center-circle and FT-circle points.
   - Option 1: keep the 33-point head and drop the extra points when converting your labels.
   - Option 2: train a FIBA-layout head instead.

   My default if you don't decide: option 1, because the converter is trivial with
   `ROBOFLOW_COURT_33`.
3. **Use the keypoint calibration for g2?** Look at the overlays in
   `data/interim/eval/kp_v1_LntNlvW63Go/` (green = keypoints, red = camera tracker).
   - If you agree the right-half red lines are wrong, `full_kp1` should replace `full_r1` for
     g2.
   - Or try the hybrid (`--fallback`).

   I didn't switch anything.
4. **ROADMAP Phase 1:** "Coverage classifier v1" and "Team summary" look built
   (`plays/coverage.py` + `configs/coverage.yaml`, `plays/summary.py`) but are unticked. I
   left them as they are.

## 6. Licenses and data

- `basketball-court-detection-2` v22 (Roboflow Universe, user roboflow-jvuqo): **CC BY
  4.0**, credited in RESULTS/SECURITY. The images and labels stay in `data/raw/` and aren't
  redistributed. If `court_kp_v1` weights or images trained on it are ever published, add the
  attribution.
- `yolo26m-pose.pt`: Ultralytics, **AGPL-3.0**. Only `cv/detector.py` imports ultralytics.
- SportVU 2015-16 (benchmark input) and NBB broadcasts (g1/g2, training games): read
  locally, nothing committed.
- Nothing from `data/`, `models/`, video or weights is in the branch.

## 7. Things I'm unsure about

- The 33-point layout comes from my own inference. The check is strong (≤ 0.05 m on the
  unambiguous points), but it isn't documentation.
- `plausible_view` assumes the main camera sits on the near side, with +x to the right in
  the image. Reverse-angle or baseline cameras will be rejected, which is fine for now.
- "Agreement" between two homographies isn't accuracy. The g2 right-half verdict rests on
  ~10 overlays I looked at.
- Stretching frames to 576×576 matches the dataset, but I didn't compare it with letterboxed
  inference.
- The synthetic benchmark gives the stitcher perfect team labels, so it overstates the gain.
