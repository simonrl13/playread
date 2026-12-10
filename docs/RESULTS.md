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
- 2026-12-10, game 0021500492: visual check of 3 randomly sampled PnRs (seed 0) found 1 real
  PnR, 1 screen-to-free-an-inbound-receiver and 1 rebound scrum → rules tightened (commit
  629ec7d); a new sample of 3 all looked like ball screens. n = 3 is not a precision number.
- Transition rate (transition / classified possessions), game 0021500492: TOR 14.3% (12/84),
  CHA 17.3% (14/81). A descriptive stat from the classifier, not an accuracy.
