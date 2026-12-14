# Status — 2026-12-14

## Update: decisions of 2026-12-14 (human-in-the-loop PnRs)

- **Product design:** recall-first PnR candidates on video + human confirmation; coverage only
  on confirmed PnRs (README "Product design", ROADMAP Phase 2b). Later, Synergy PnR clips can
  be the candidate source.
- **Candidates** (`plays/candidates.py`, `configs/video_pnr.yaml`): BH + a teammate within 3 m
  + any defender within 3 m of the contact point; partial information allowed. On g2 there
  are 155 candidates in 39 live minutes (36 in 3P).
- **Confirm mode:**
  `uv run --extra cv python scripts/video_pnr.py confirm --dir data/interim/cv/LntNlvW63Go/video_pnr --game-id g2 --period 3`
  Open the printed URL. Each candidate is a 6 s clip at 10 fps, with BH (yellow) and S (blue)
  marked and a red border at the candidate moment. Keys: y / n / u; space pauses; arrows step.
  Coverage is optional. The seconds spent per decision are logged.
- **Coverage with partial info:** classified from BH, S, BHD and SD only, `unclear` when one of
  them is missing for more than 30% of the window (was `unknown` for a missing SD).
- **Clock runs corrected:** halftime highlight packages with their own scorebug had been
  counted as live play. Now g1 has 2305 s in 80 runs and g2 2366 s in 66.

### PnR ground truth: what to watch

**g2 (Mogi x Unifacisa), period 3 = 10:00 of game clock.**
YouTube `LntNlvW63Go` from **1:16:39 to 1:35:19** (local file `data/raw/video/LntNlvW63Go/full.mp4`,
same timestamps): https://www.youtube.com/watch?v=LntNlvW63Go&t=4599s

Write one line per real PnR into `data/labels/g2/video_pnr_gt_3P.txt` (template there), with
the game clock when the screen is set: `3P 6:40`, or `3P 45.2` in the last minute; a note may
follow. Then:

    uv run --extra cv python scripts/video_pnr.py eval --gt data/labels/g2/video_pnr_gt_3P.txt \
        --runs data/interim/cv/LntNlvW63Go/clock/runs.csv --track-dir data/interim/cv/LntNlvW63Go/full_r1 \
        --dir data/interim/cv/LntNlvW63Go/video_pnr --game-id g2 --period 3

It reports the strict pipeline's recall with the funnel (first lost step per real PnR:
not processed, mapping/truncation, BH unknown, no window, screener not tracked, defender
matching, thresholds, IDs), the candidates' precision/recall, and, once you've confirmed
the 3P candidates, the confirmed precision/recall and minutes per game. **Mark the ground
truth before confirming the candidates**, so the candidates don't steer what you mark.


Autonomous session (Simon away ~1.5 h). Numbers below are also in `docs/RESULTS.md`
(validation / descriptive notes; nothing here is a test-set number). Test games g3/g4 were not
touched.

## Done

1. **Round-1 detector** (`det_r1`). The corrected boxes from CVAT (r1-g1-boxes: 80 frames, 817
   boxes; val-g2-boxes: 20 frames, 271 boxes) are exported with `scripts/cvat_pull.py`.
   `det_r1` is fine-tuned from `det_public_v1` on public train + g1 ×3 (30 epochs, local RTX
   5050, ~40 min). Validation on g2 (Mogi arena, unseen):

   | class (n) | baseline mAP50 | det_r1 mAP50 | det_r1 P / R |
   |---|---|---|---|
   | player (197) | 0.95 | 0.95 | 0.96 / 0.85 |
   | referee (51) | 0.85 | 0.81 | 0.68 / 0.90 |
   | rim (18) | 1.00 | 1.00 | 0.98 / 1.00 |
   | ball (5) | 0.65 | 0.61 | 0.71 / 0.60 |

   **No measurable gain, and the comparison is biased towards the baseline:** 263/271 g2 boxes
   are its own pre-labels, accepted unchanged. Five balls is not a sample.
2. **Overlay masking** (`cv/overlay.py`). Boxes under the scorebug or logos are dropped. Boxes
   touching an overlay or the left/right/bottom frame edge are flagged `truncated`: they keep
   their identity but lose their court position (short gaps are interpolated).
3. **Game clock** (`cv/scoreboard.py`, `scripts/game_clock.py`). Template OCR of the scorebug
   clock and period, with no new dependency; the templates are glyphs cut from the training
   games and labelled once (`scripts/clock_templates.py`). It produces clock-running runs and
   `period` / `game_clock` columns, the same ones SportVU provides, so the plays layer's
   dead-ball rule now works on CV.
   The clock-running time found is 2331 s on g1 (97% of 40 min) and 2385 s on g2 (99%). Inside
   runs, reads stay within 0.5 s of a 1 s/s countdown (p95).
4. **Already built on 2026-12-13** (commit 7492f7b):
   - camera segments and replay flags;
   - ByteTrack vs BoT-SORT, with camera-motion compensation from LK optical flow;
   - tracklet stitching;
   - ball holder.

   New this session: `cv_track.py --live runs.csv` processes clock-running intervals only and
   reports per-segment track stats.

## Full-game runs (finished)

5. Full pipeline with `det_r1`, live intervals only. Trackers are ByteTrack (buffer 90) and
   BoT-SORT with camera-motion compensation, each with and without stitching. g1 runs at
   stride 3 (~10 Hz), g2 at stride 6 (10 Hz). The driver waits for the g2 clock scan, then
   runs g1 and then g2 (~40 min each at ~0.1 s per processed frame).
   Outputs: `data/interim/cv/<id>/full_r1/results.md`, logs in `data/interim/full_g{1,2}.log`.
   Results are under "Full-game results" below.

## What broke / caveats

- **The g2 validation set can't show a detector gain** (it was pre-labelled by the baseline).
- **Ball:** on g1 (15 min, baseline detector) the ball was found in 18% of frames. NBB ball
  examples are few (39 in round 1), so expect ball-holder coverage to stay low.
- **PnRs on CV output:** 0–1 detected on the 15-min g1 clip. The screen rule needs the screener
  and the screenee's defender within 1.5 m, and at the screen one of them is usually occluded
  (not detected). Player speeds match SportVU, so it isn't position noise.
- **g2 mapping:** g2 has only left-side keyframes (no right-side view was found). The run
  reports 98.8% of frames "mapped", but right-half frames are reached by chaining and may be
  wrong. The court-keypoint model (round-1 keypoint jobs) is what fixes this.
- **CPU contention:** clock scans, training and the video pipeline slow each other down a lot
  (three at once is about 10× slower), so I ran them one after another.

## What I need from you (updated after the decisions below)

Still open:
1. **Keypoint jobs** (job 2 = g1, then job 4 = g2 val): your top priority. They fix the
   mapping, which the screen rules depend on.
2. **Unbiased detector validation:** label CVAT task **val-g2-boxes-blank** (task 8, 15 g2
   live-play frames, no pre-labels) from scratch. Then I report both detectors on it
   (`scripts/cvat_pull.py` + `scripts/eval_detector.py`).
3. **Round-2 detector frames** (ball, players overlapping at screens): still to decide.
   Confirmed PnR clips are now the natural source: frames around confirmed screens are exactly
   where the detector loses players.

Closed: "relax the strict screen rule?" is superseded by the recall-first candidates + human
confirmation design.

## Full-game results

`det_r1`, live (clock-running) intervals only, ~10 Hz. These are training games with no
ground truth, so the numbers are descriptive. "Stable ids / 5 s" = player ids present in
≥ 95% of a 5 s window (ideal 10). PnR stable = BH, S, BHD and SD each keep one id over the
±2.5 s around the screen.

**g1** (Unifacisa x Brasília): 2331 s live in 86 runs → 23,291 frames, **96.9% mapped**, 117
camera segments (median 16 s), 3 replays dropped.

| tracker | tracks | median track | per segment: tracks / median track | stable ids / 5 s (median) | ≥ 8 stable | windows | PnRs | PnR stable |
|---|---|---|---|---|---|---|---|---|
| ByteTrack | 3578 | 3.9 s | 26 / 3.9 s | 2 | 0.5% | 161 | 2 | 0 |
| ByteTrack + stitch | 2460 | 6.7 s | 19 / 6.8 s | 4 | 4.0% | 162 | 3 | 0 |
| BoT-SORT + CMC | 3019 | 4.7 s | 22 / 4.8 s | 3 | 1.0% | 166 | 2 | 1 |
| **BoT-SORT + CMC + stitch** | **2179** | **7.4 s** | **16 / 7.7 s** | **4** | **6.8%** | **168** | **5** | **1 (20%)** |

Ball holder (all variants): **held 59%, air 10%, unknown 31%** (the 15-min run with the
baseline detector, live and dead ball: 37 / 5 / 58%; the two runs differ in detector *and*
in frame selection, so this is not a clean detector comparison).

**g2** (Mogi x Unifacisa, 60 fps): 2385 s live in 69 runs → 23,845 frames, **98.8% "mapped"**,
73 camera segments (median 30 s), no replays flagged. The first run crashed in stitching (a
tracklet with every box truncated by the scorebug had no position); fixed in bc0e5c4 with a
test, and re-run from the detection cache.

| tracker | tracks | median track | per segment: tracks / median track | stable ids / 5 s (median) | ≥ 8 stable | windows | PnRs | PnR stable |
|---|---|---|---|---|---|---|---|---|
| ByteTrack | 3341 | 4.2 s | 42 / 3.9 s | 2 | 0.4% | 122 | 0 | – |
| ByteTrack + stitch | 2465 | 6.6 s | 30 / 6.9 s | 3 | 2.1% | 125 | 0 | – |
| BoT-SORT + CMC | 2892 | 4.8 s | 33 / 4.9 s | 2 | 0.6% | 132 | 2 | 0 |
| **BoT-SORT + CMC + stitch** | **2101** | **7.3 s** | **26 / 7.2 s** | **4** | **3.6%** | **130** | **2** | **0** |

Ball holder: held 54%, air 8%, unknown 39%.

**Treat g2's 98.8% "mapped" with suspicion.** "Mapped" means the camera tracker produced a
homography; g2 has only left-side keyframes, so the right half is reached by chaining from
the left one and may drift. That can't be checked until the g2 keypoint labels exist.

**Both games together:** PnR-window ID stability = **1 of 7 PnRs** with all four roles stable.
Seven PnRs in 80 minutes of live play (SportVU gives ~40–50 per game) confirms that screen
detection on CV output is the bottleneck, not tracking alone.
