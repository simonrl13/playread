# Results

Only numbers in this file go on the résumé / README / LinkedIn. Record date, data and commit.

| Component | Metric | Value | Eval set | Date | Commit |
|-----------|--------|-------|----------|------|--------|
| PBP → tracking shot alignment (SportVU) | shot distance at detected release vs. PBP distance: median abs. error / share within 3 ft | 1.3 ft / 86.9% (5 of 160 off by > 8 ft) | 160 FGA with a distance, game 0021500492 (`scripts/eval_shot_alignment.py`) | 2026-12-10 | 629ec7d |
| Possession type classifier (SportVU) | accuracy vs. hand labels | – (10 sampled possessions sent for visual check; no labels yet) | hand-labeled possessions | | |
| Screen / PnR detection (SportVU) | precision / recall vs. hand labels | – (no labels yet; see note) | hand-labeled screens | | |
| Coverage classifier (SportVU) | accuracy / confusion matrix | – | ~100 hand-labeled PnRs | | |
| Shot filter | precision / recall | – | ~300 NBB frames | | |
| Detector (YOLO26) | mAP50 (player, ball) | – | held-out incl. NBB frames | | |
| Tracker | ID switches / min | – | labeled NBB clip | | |
| Team clustering | % correct | – | labeled crops | | |
| Court homography | reprojection error (m) | – | held-out NBB frames | | |
| Coverage on NBB (end-to-end) | accuracy | – | 30 hand-checked PnRs | | |

## Notes (not metrics)
- 2026-12-12, `det_public_v1` (YOLO26-m, 1024 px, 60 epochs on Roboflow
  basketball-player-detection-3 v18 remapped to player/ball/referee/rim): mAP50 0.97 / mAP50-95
  0.77 on **that dataset's own validation split** (ball 0.90, player 0.99, referee 1.00, rim
  1.00). Not an NBB number: used only to pre-label round 1. NBB numbers come after round 1.
- 2026-12-12, round-1 pre-labels (g1): 560 candidate frames (one per 15 s), 279 with a
  plausible camera-tracking homography; 80 box frames (679 boxes: 532 player, 100 referee,
  26 rim, 21 ball) and 60 keypoint frames (~14 visible court points per frame) loaded in CVAT.
- 2026-12-12, NBB CV data split (by game): train g1 Unifacisa x Brasília (Arena Unifacisa),
  g2 Mogi x Unifacisa (Mogi); test g3 Pato x Franca (Pato), g4 Corinthians x Unifacisa
  (Corinthians). **Test arenas are unseen in training.** **Unifacisa's uniforms appear in both
  train and test** (g4) — team-clustering results on g4 are partly on seen uniforms; g3 has none.
- 2026-12-12, TOR@CLE (0021500511) excludes 40/178 possessions vs 4–14 in the other games: the
  raw SportVU file has ~18% less tracking (66,940 frames vs 81,674 for CHI@TOR at 25 Hz). 16
  possessions have no tracked frames at all and 17 have < 90% tracking coverage → `unknown`.
  Missing source data, not a pipeline bug; the classified possessions are fine. Keep it in
  summaries but flag that its PnR counts cover ~80% of the game.
- 2026-12-12, PnR coverage v1 + outcome on 5 SportVU games NOT in the labelling sample
  (0021500507, 0021500511, 0021500497, 0021500520, 0021500504): 419 PnRs; predicted mix blitz
  23%, drop 35%, switch 19%, hedge 4%, other 19%. Blitz is likely over-counted (screen
  contact) — to be settled on the tune half of the labels, not by eye.
- 2026-12-12, CV baseline on a 90 s NBB clip (no ground truth): 77% of frames mapped to the
  court, ball found in 23% of mapped frames, 388 track ids for ~13 people (ID switches). Details
  in docs/PHASE2_BASELINE.md.
- 2026-12-10, game 0021500492: visual check of 3 randomly sampled PnRs (seed 0) found 1 real
  PnR, 1 screen-to-free-an-inbound-receiver and 1 rebound scrum → rules tightened (commit
  629ec7d); a new sample of 3 all looked like ball screens. n = 3 is not a precision number.
- Transition rate (transition / classified possessions), game 0021500492: TOR 14.3% (12/84),
  CHA 17.3% (14/81) with the first, time-based rules. Superseded.
- 2026-12-10, review of the check GIFs by Simon: halfcourt 3/3 and PnRs 3/3 correct; 3 of 4
  transition/early-offense calls wrong (layup against a set defense counted as transition;
  quick halfcourt sets counted as early offense) → rules rewritten around "defense set".
  These 8 possession + 3 PnR verdicts are in the label store as `source: review` (they are
  not a random sample: don't report them as accuracy).
- With the defense-set rules (commit 9ff89c1 + config), game 0021500492: TOR transition 6.0%
  (5/83), early offense 1, halfcourt 77; CHA transition 18.8% (15/80), early offense 0,
  halfcourt 65. Descriptive, not an accuracy; sensitive to `defense_set.max_mean_speed`
  (1.5 m/s: TOR 13.3%, CHA 21.3%).
