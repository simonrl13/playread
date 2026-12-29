# Results

Only numbers in this file go on the résumé / README / LinkedIn. Record date, data and commit.

| Component | Metric | Value | Eval set | Date | Commit |
|-----------|--------|-------|----------|------|--------|
| PBP → tracking shot alignment (SportVU) | shot distance at detected release vs. PBP distance: median abs. error / share within 3 ft | 1.3 ft / 86.9% (5 of 160 off by > 8 ft) | 160 FGA with a distance, game 0021500492 (`scripts/eval_shot_alignment.py`) | 2026-12-10 | 629ec7d |
| Possession type classifier (SportVU) | accuracy vs. hand labels | – (10 sampled possessions sent for visual check; no labels yet) | hand-labeled possessions | | |
| Screen / PnR detection (SportVU) | precision / recall vs. hand labels | – (no labels yet; see note) | hand-labeled screens | | |
| Coverage classifier (SportVU) | accuracy / confusion matrix | – | ~100 hand-labeled PnRs | | |
| Shot filter | precision / recall | – | ~300 NBB frames | | |
| Detector (YOLO26) | mAP50 (player, ball) | – (test) | held-out incl. NBB frames | | |
| Detector `det_r1` — **validation, not test** | mAP50 player / referee / rim / ball (P / R) | 0.95 (0.96 / 0.85) / 0.81 (0.68 / 0.90) / 1.00 / 0.61 (n = 5); untrained-on-NBB baseline `det_public_v1`: 0.95 / 0.85 / 1.00 / 0.65 | g2 validation task: 20 frames, Mogi arena (unseen in training), 271 boxes; biased towards the baseline (see note) | 2026-12-14 | e813532 |
| Tracker | ID switches / min | – | labeled NBB clip | | |
| Team clustering | % correct | – | labeled crops | | |
| Court keypoints `court_kp_v1` → homography — **public NBA test split, not NBB** | court error of the labelled points under the predicted homography: per-frame median, then median / mean / p90 over frames; fit rate | **0.098 m** / 0.114 / 0.148 m; 98.3% of frames < 0.5 m; fit 99.1% (115/116); label floor (homography from the labels themselves) 0.048 m; PCK@5 px 0.80 at 576 px | basketball-court-detection-2 v22 `test` (116 frames, NBA courts), never used for any choice | 2026-12-15 | c873fc9 |
| Court keypoints `court_kp_g1_snap_long` → homography — **NBB, one arena only** | court error of the hand-labelled points under the predicted homography: per-frame median, then median / mean / p90 over frames; fit rate | **0.23 m** / 0.25 / 0.38 m; 21/21 frames < 0.5 m; fit 21/21; label floor 0.10 m (`court_kp_v1`: fit 8/21, 0.72 m on those; camera tracker: 0.44 m, 12/21 < 0.5 m) | g1 (Arena Unifacisa), 21 hand-labelled test frames, minutes apart from the training frames but the **same game and arena** | 2026-12-16 | a3000c7 |
| Court keypoints `court_kp_g1_snap_long` → homography — **NBB, second arena (Mogi), unseen in training** | same metric | **0.30 m** (95% CI 0.20–0.37) / 0.38 / 0.77 m; 12/15 frames < 0.5 m; fit 15/15; label floor 0.05 m (`court_kp_v1`: fit 14/15, 0.34 m: the g1 fine-tuning makes no clear difference here) | g2 (Mogi's arena), 15 frames hand-labelled from scratch, at least 60 s apart, none used for training or any choice | 2026-12-17 | feat/g2-court-result |
| Player position (box → court), g1 — **one arena only** | distance between the pipeline's position and the point between the player's feet (body-pose ankles on the hand-labelled court): median / p90 | **0.66 m** (95% CI 0.56–0.73) / 1.01 m; with the free-throw correction (`--foot-raise 0.055`) 0.30 m (0.27–0.37) / 0.64 m; camera tracker, no correction: 0.87 / 2.06 m | 124 players (of 177 on court) in 21 g1 test frames; not hand labels (see note) | 2026-12-17 | b101251 |
| Possessions from the scorebug, g1 — **one arena only** | points per team vs the final score; score changes where the team found attacking (shot clock + side of the court) is the team that scored | 73–59, equal to the final score; **61 of 64** (95%); 139 possessions (70 Unifacisa, 69 Brasília). Number and boundaries not yet checked against an outside source | whole g1 broadcast, `scripts/video_possessions.py` | 2026-12-17 | PR #8 |
| Usable possessions (ids + ball holder), g1 — **one arena only** | Unifacisa half-court possessions with ≥ 4 attackers tracked and ball holder known, each ≥ 80% of the settled time; gate ≥ 30 | **12 of 60: gate not met** (attackers alone 38, ball alone 17; Brasília 2 of 62). Coverage, not accuracy: whether the ids and holders are right waits for the clip review | whole g1 broadcast, same script | 2026-12-17 | PR #8 |
| Ball model `ball_c` (round 3), g1 — **one arena only**; yes/no check, judged model output, **not recall** | share of 200 random live frames whose top candidate (conf ≥ 0.3) is a ball Simon confirmed / precision of the judged spots | **0.625 / 0.94** (17 spots never asked, left out); round 2 `ball_b` 0.59 / 0.95, round 1 `ball_a` 0.52 / 0.94, `det_r1` 0.26 / 0.82. Each frame scored by the half-game model that never saw it (the answers trained the other half) | 200 random live frames of g1, Simon's yes/no answers (2026-12-18) | 2026-12-18 | this PR |
| Usable possessions, three Unifacisa home games — **one arena only** | same definition and gate as the g1 row; per game g1 / g5 Botafogo / g6 Paulistano | **45 of 174: gate met** (20 of 60 / 13 of 59 / 12 of 55). Round 2 ball model: 45 too (19 / 15 / 11). Coverage, not accuracy: ids and holders still unchecked (clip review) | three whole broadcasts, same arena, same scripts | 2026-12-18 | this PR |
| Usable possessions, three Unifacisa home games, after the overtime and second-colour fixes — **one arena only** | same definition and gate | **44 of 180: gate met** (g1 20 of 60 / g5 15 of 65 / g6 9 of 55). Opponents: Brasília 9, Botafogo 10, Paulistano 6 (was 0). g6 Unifacisa drops 12 → 9 because the old labels counted Paulistano players as Unifacisa. Coverage, not accuracy (clip review pending) | three whole broadcasts, ball model `ball_c` | 2026-12-21 | this PR |
| Clip review, g1 — **one arena only**; 30 random Unifacisa half-court possessions, Simon's answers | id jumps; ball holder right; attacking team right; START and END within about 2 s | **0.9 jumps per possession** (0.44 per 10 s of play, 12 clips without one); **ball holder 80 of 85, 94%** (87–97%; held 64/68, in the air 16/17, 5 unclear); **team 30 of 30**; **boundaries 17 of 30, 57%** (39–73%): 4 start wrong, 9 end wrong, 2 both | 30 clips, `scripts/clip_review.py score --game-id g1` | 2026-12-23 | this PR |
| Possession ends after a side change, g1 — **one arena only**; automatic re-check against the clip review, no new answers | the 8 wrong ends cut by a side change; the 17 clips Simon passed; whole-game points and usable counts | **7 of 8 ends moved earlier**, by 2.5–6.2 s of live play, each now within 2 s of the new shot clock starting (the 8th: no shot-clock start in the 10 s window). **16 of 17 passed clips unchanged** (within 1 s); one (c26) moved 4.2 s the same way. Points unchanged in all three games. Usable Unifacisa **21 / 15 / 9 = 45, gate met**. Boundaries after the fix *estimated* (not re-judged) at 22–23 of 30 | g1 review answers, three whole broadcasts | 2026-12-24 | this PR |
| Action detection (milestone 3), g1 — **one arena only**; **test split**, scored once, pre-registered | precision / recall / F1 within 1.0 s vs Simon's taps (Wilson 95% CI), all five types pooled; per type in the note | **all 20 test possessions: P 0.42 (0.26–0.59), R 0.29 (0.18–0.43), F1 0.34** (13 of 45 taps, 31 detections); screens (P+O as one type) P 0.50, R 0.26, F1 0.34. **5 usable possessions: P 0.73 (0.43–0.90), R 0.57 (0.33–0.79), F1 0.64** (8 of 14). Tune split (10, used to set thresholds, not a result): F1 0.51 | 20 hand-tapped test possessions, `scripts/tap_actions.py score --split test` | 2026-12-29 | d344d40 |
| Tracking at screen moments, g1 — **one arena only**; before / after gap recovery; never on the 20 spent test possessions | share of attacker samples with their own box within ±1 s of a screen moment; windows with a jump (> 2 m in one 0.1 s step); hidden-box check (boxes of the lineup hidden, then recovered) | **Simon's 17 screen taps (tune): 0.815 → 0.846, target ≥ 0.85 missed**; 118 candidate screens, all five attackers: **0.783 → 0.820, target ≥ 0.82 met**; the screen's two attackers 0.890 → 0.934; jumps unchanged (7.1% → 7.1%; 7.5% → 7.6%, limit +1 point). Hidden boxes: **93.7% back on the right player, 2.0% wrong** (targets ≥ 90%, ≤ 3%) | g1 tune taps, candidates and random moments of untapped half-court possessions | 2026-12-29 | this PR |
| Coverage on NBB (end-to-end) | accuracy | – | 30 hand-checked PnRs | | |

## Notes (not metrics)

- 2026-12-29, **pre-registration: fresh milestone 3 test set (games A and B, one arena),
  fixed before any tapping.** The first test split (g1) is spent: scored once (F1 0.34) and
  not scored again. The tracking changed since (gap recovery), so the detectors get a new set.
  - *Draw.* Seed 20261229 over the 118 Unifacisa half-court possessions of g5 (A, Botafogo,
    63) and g6 (B, Paulistano, 55), as built with gap recovery (`poss.parquet` sha256 g5
    `48fbdaf23e65b5ec…`, g6 `ac5d2479aa96fc53…`); manifest
    `data/labels/m3_fresh/action_tap_manifest.json` (local), sha256 `5c73c894d5bfe051…`.
    **All 20 are test, no tune split: nothing is tuned on A or B.** g5: 10, 35, 72, 78, 119,
    121, 140. g6: 3, 5, 11, 17, 50, 54, 58, 79, 87, 96, 100, 118, 124. Usable among them: 6
    (g5 2, g6 4). Clips shuffled across the two games, 416 s in all.
  - *Detectors, frozen.* `plays/actions.py` and `configs/actions.yaml` as tuned on the g1 tune
    split (d344d40), on tracks with gap recovery (`configs/possessions_video.yaml` as merged
    with this note). No change to detectors, their config or the tracking before the score.
    Detections are produced from the merged commit with `scripts/detect_actions.py run --set
    m3_fresh` and scored once with `scripts/tap_actions.py score --game-id m3_fresh --split
    test` (refuses a dirty tree and a second run; records commit and detections hash).
  - *Scoring.* Unchanged from the 2026-12-24 pre-registration: same five types, 1.0 s window
    (inclusive), one to one, closest pairs first, double presses and double detections within
    1.0 s merged; precision, recall, F1 with Wilson 95% intervals per type, pooled and for
    "screen"; all 20 and the usable ones, in one run. No pass mark. Simon taps without seeing
    any detector output, by docs/TAPPING.md including the rulings of 2026-12-28.
- 2026-12-29, **tracking at screen moments: diagnosis and gap recovery (g1, one arena).**
  The 20 test possessions of the first draw are spent: they are left out of everything here
  and will not be scored again.
  - *Diagnosis* (`scripts/screen_tracking.py`, `tracking/screen_diag.py`). Moments: Simon's 17
    screen taps on the 10 tune possessions (all five attackers); 118 screen candidates
    (recall-first ball screens plus the M3 screen detector) on half-court possessions never
    tapped (the screen's two attackers, and all five); 176 random moments of the same
    possessions. Per attacker, ±1 s at the video rate. At the tapped screens: 54% of attacker
    windows fully seen, 18.5% of samples without the attacker's own box (6% filled by a guess,
    13% no position). Real id trouble is rarer: a jump > 2 m in one 0.1 s step in 7% of the
    windows, a change of track fragment in 12% (a 0.9 m threshold first counted feet jitter:
    5% of all 0.1 s steps are longer than 0.8 m). Why the box is missing, at the tapped
    screens: no box at all although in the picture 32%, the attacker's path doesn't cover the
    moment 26%, a player box that no slot took 16%, outside the picture 13%, the attacker's
    box merged with another player's 8%, only a referee box 5%. For the screen's two attackers
    (candidates) the boxes nobody took (42%) and merged boxes (33%) dominate. Of the boxes
    nobody took near a missing attacker, 54% never reached the tracking table (median
    confidence 0.86), 27% were same-team fragments the lineup step left out, 19% had the
    other team's vote.
  - *Fix chosen: gap recovery* (`tracking/recover.py`, `recover:` in
    `configs/possessions_video.yaml`), between the lineup step and repair. A slot without its
    box in a frame predicts its position from its own sightings (inside gaps ≤ 2 s, or ≤ 1 s
    past a path's end); leftover player boxes within 0.75 m + 3 m/s × time to the nearest
    sighting (≤ 2 m) are matched one to one, nearest first; a box two slots want about equally
    (within 0.3 m) goes to nobody; no chaining from recovered boxes. Targets fixed before the
    run (above). 5.0% of the lineup rows of g1 are now recovered boxes.
  - *Result*: see the table row; one of the two coverage targets missed by 0.004 (17 moments).
    Not tuned further on these moments. What is left is mostly not a box-assignment problem:
    at the tapped screens, after recovery, no box although in the picture 38%, path not
    covering the moment 31%, outside the picture 17%. Hidden-box check: 3 seeds, about 11,500
    hidden boxes each, easier than a real occlusion gap.
  - *Side effect*: usable possessions of g1 (gate unchanged) rise from 21 to 28 (Unifacisa)
    and 9 to 20 (Brasília), half-court counts 58 → 59 and 60 → 61. Points and possessions
    unchanged. Rebuild: `scripts/video_possessions.py build ... --balls <id>/ball/ball_c.parquet`.
- 2026-12-29, **milestone 3 action detectors: tuned on 10, scored once on 20 (g1, one arena).**
  - *Detectors* (`plays/actions.py`, `configs/actions.yaml`, commit d344d40). Pick-and-roll and
    off-ball screen: the SportVU screen detector (`plays/screens.py`) unchanged, on the
    possession tracks resampled to 25 Hz (`tracking/video_views.py`), ball at the holder. Video
    positions jitter, so the screener may move up to 2.0 m/s (SportVU 1.0) and speeds are
    smoothed over 0.5 s. Handoff: the ball goes from one attacker to another within 0.5 s while
    they stand within 1.5 m. Cut: an attacker without the ball runs ≥ 3.5 m/s for ≥ 0.6 s,
    ≥ 2.5 m closer to the rim, ending within 6 m of it, and not around a screen. Isolation:
    the holder (ball ≥ 1.5 s) drives ≥ 2 m/s from within 9 m of the rim, ≥ 1.5 m closer in 1 s,
    every teammate ≥ 4 m away, no screen for the holder within 2 s. No time shift.
  - *Tuning, tune split only.* A grid of 144, then 256 settings (`scripts/detect_actions.py
    tune`); ties kept the SportVU value. Changes that held up: screener speed 2.0, cut speed
    3.5, isolation within 9 m of the rim (removed 5 of 5 false isolations, but also left no
    isolation found among the tune possessions). A rule that a run starting next to the holder
    is a roll, not a cut, changed nothing and was dropped. Time shifts did not help (best
    pick-and-roll shift −0.25 s gained one match, against a reaction delay): none used. The
    tune split had no handoff and one isolation, so those two rules are set from the
    definitions, not tuned. Tune result: 9 of 21 taps, 14 detections, F1 0.51.
  - *Test, once* (guard `action_tap_test_scored.json`: commit d344d40, detections sha256
    `0c363eec34afc70e…`). All 20: pick-and-roll 4 of 17 taps (5 detections, P 0.80, R 0.24);
    off-ball screen 4 of 14 (11, P 0.36, R 0.29); handoff 1 of 3 (3); cut 3 of 6 (9, P 0.33,
    R 0.50); isolation 1 of 5 (3). Usable 5: pick-and-roll 3 of 7 (3 detections, all right),
    off-ball screen 3 of 4 (6), handoff 1 of 1, isolation 1 of 1, cut 0 of 1 (0).
  - *Reading.* Detections are mostly right when they fire on possessions with good tracking
    (usable: 8 of 11 right), but most actions are missed: recall 0.29 overall, 0.24 for ball
    screens. The tune-to-test drop (F1 0.51 → 0.34) is within the noise of 21 and 45 taps but
    also a sign of fitting a small set. The tracks, not the rules, limit recall on the
    non-usable possessions (missing attackers, wrong ids at the screen). Per-type intervals for
    handoff and isolation (3 and 5 taps) are too wide to read.
- 2026-12-28, **milestone 3 reference tapped (g1, one arena).** All 30 possessions saved
  (`data/labels/g1/action_tap.jsonl`, local), 43 min of tapping, no detector output seen. 70
  taps: 25 pick-and-roll, 25 off-ball screen, 11 cut, 6 isolation, 3 handoff; 4 possessions
  with nothing to mark. Handoff and isolation are rare in this set, so their per-type numbers
  will have wide intervals; the pooled and "screen" numbers carry the result. Simon may have
  missed a cut or two, which would lower the measured cut precision only. Rulings given during
  tapping (definitions unchanged, written into docs/TAPPING.md): a ball screen that ends in a
  switch is `P`, plus `I` if the switch is then attacked one-on-one; a turned-down or ghost
  screen (no contact) is not `P`; a handoff is hand to hand or a flip at arm's length; a cut
  is tapped whether or not the cutter gets the ball; a transition possession with no action
  is `N`.
- 2026-12-24, **pre-registration: milestone 3 action scoring (g1, one arena), fixed before any
  tapping.**
  - *Reference.* Simon taps the actions of 30 Unifacisa half-court possessions of g1 in plain
    clips (possession ± 2 s, half speed, no tracking or detector output shown;
    `scripts/tap_actions.py`, keys and moments in docs/TAPPING.md). Possessions with nothing
    to mark are kept.
  - *Draw.* Seeded (20261224) from the 58 half-court Unifacisa possessions of the 2026-12-24
    build (`poss.parquet` sha256 `e1411dba554a219e…`; manifest
    `data/labels/g1/action_tap_manifest.json`, sha256 `99cb845e13d67b1c…`, local). **Tune
    (10):** 5, 11, 25, 29, 31, 70, 73, 108, 120, 126. **Test (20):** 1, 9, 13, 27, 35, 38,
    40, 42, 44, 50, 52, 56, 79, 87, 93, 99, 103, 106, 128, 130. Clips are shuffled, so the
    split can't be read from the order. Usable possessions among them: 4 tune, 5 test.
  - *Matching.* Five types: pick-and-roll, off-ball screen, handoff, cut, isolation. A tap and
    a detection match when they have the same type and are at most **1.0 s** apart (inclusive),
    in video time; one to one, closest pairs first. Taps of one type closer than 1.0 s to the
    previous kept one are one tap (double press); detections are merged the same way. Only
    detections inside the clip (the live stretches shown) count.
  - *Metrics.* Precision, recall and F1 with Wilson 95% intervals, per type; pooled over all
    types (sum of per-type counts); and "screen", with pick-and-roll and off-ball screen as one
    type (right moment, wrong kind of screen). Reported for all 20 test possessions and, in
    the same run, for the usable ones among them. No pass mark is set.
  - *Tuning and test.* Thresholds and one constant time shift per type (reaction time) may be
    tuned on the 10 tune possessions only. The detector code and config are then committed;
    the test split is scored once (`score --split test` refuses a dirty working tree and a
    second run, and records the commit and a hash of the detections). Any later change is
    reported as a new, separate result.
- 2026-12-24, **clip review of g1 and the possession-end fix (one arena).**
  - *Review.* Simon judged 30 random Unifacisa half-court possessions (numbers in the table).
    The score command's 168 min is inflated by two clips left open (each capped at an hour);
    the real time was about 49 min. No numeric targets were set for ids or holder; the
    simulation (2026-12-17) kept 84–89% of ball screens at one id swap per 10 s, and g1 has
    0.44. Ball holder wrong in c03, c06 (twice), c08, c21. Most jumps: c04 and c05 (3 each;
    c05's three within 1 s at the clip's end).
  - *Wrong ends.* 8 of the 10 reviewed possessions cut by a side change (players crossing to
    the other half) had a wrong END, against 1 of 14 cut by a shot-clock reset and 0 of 6 by a
    clock stop. In each, the new team's shot clock had started a few seconds earlier, often
    right after a restart (throw-in after a dead ball), so the old possession kept the
    other team's restart. Fix (`side_back_s: 10` in `configs/possessions_video.yaml`): the
    old possession now ends where the shot clock last started up to 10 s before the side
    change; the new one still starts when the players cross (the few seconds of backcourt in
    between belong to neither). A restart stretch shorter than `min_s` is dropped, so the
    possession ends at the clock stop. c04 is unchanged: its shot clock started 16.6 s before
    the crossing.
  - *Re-check, without new answers.* Moved: c01, c07, c09, c12, c18, c23, c25 (all judged
    END wrong) and c26 (judged right before; same pattern, 4.2 s of the opponent's restart
    removed). Points per game unchanged (g1 73–59; g5 attached 97–90 of 104–95; g6 67–63 of
    71–63) and score-team agreement unchanged. Half-court possessions per game drop by 0–2 and
    usable Unifacisa is 21 / 15 / 9 = 45 (was 44); Brasília 9, Botafogo 11, Paulistano 6.
  - *Wrong starts: a known limit.* The 6 wrong starts (c00, c02, c03, c08, c09, c11) sit on
    clean shot-clock readings: the clock jumps to 24 exactly at START. Compared with the first
    moment the new team holds the ball for ≥ 0.5 s (whole-game holder table): more than 2 s
    away in 4 of the 6, but also in 14 of the 24 starts Simon passed, so it does not explain
    them and no start rule was added.
  - *To look at the moved clips later* (own folder and answer store, the reviewed set stays):
    `uv run --no-sync python scripts/clip_review.py render --dir data/interim/cv/Yft3KKokLs4
    --video data/raw/video/Yft3KKokLs4/full.mp4 --ids 64,9,132,103,70,128,52,83
    --out clip_review_moved`, then `... review --dir data/interim/cv/Yft3KKokLs4
    --out clip_review_moved --game-id g1-moved`.
- 2026-12-21, **final scores checked, overtime and red second team fixed (one arena).**
  - *Scores.* The scorebug reader is right: its last reading is g5 **104–95** (91–91 after
    regulation, overtime 13–4) and g6 **71–63**, the real final scores. Sources: g6, the CBB
    match page ([cbb.com.br](https://www.cbb.com.br/partida/as-518793?s=n), quarters 22-19,
    18-16, 20-15, 11-13) and club/press reports; g5, no CBB match page found, press reports agree
    ([FogãoNET](https://fogaonet.com/noticias-do-botafogo/unifacisa-botafogo-nbb-2026-2027/),
    [A Palavra](https://apalavraonline.com.br/unifacisa-faz-jogo-de-cinco-periodos-contra-botafogo-e-vence-por-104-a-95-no-nbb-2026-2027/),
    [basqueteunifacisa.com.br](https://basqueteunifacisa.com.br/unifacisa-chega-a-terceira-vitoria-consecutiva-no-nbb/)). The
    league site (lnb.com.br) was not used. The earlier 102–88 / 67–63 were the points
    *attached to possessions*, not the scorebug total.
  - *Overtime fix.* The NBB scorebug keeps showing "4P" in overtime, so g5's overtime looked
    like the period-4 clock jumping back up and was dropped. Clock runs now move to period 5
    when a run starts near 5:00 after a pause of ≥ 60 s and period 4 has already run down
    (`ClockConfig`, `label_overtime`). g5: 67 → 74 runs, 2323 → 2594 s of game time. g1, g6
    and g2 unchanged.
  - *Unattached points.* Score changes the matcher could not give to a possession are now
    reported (`unattached_points`): g5 Unifacisa 7, Botafogo 5; g6 Unifacisa 4 (free throws in
    a long stoppage, and a basket scored while 29 s of clock went unread). Left unmatched rather
    than guessed. g5 attached points now 97–90.
  - *Red second team.* Teams were split on white minus black share of the shirt. Paulistano
    wear red (black share ≈ 0), so their players were weakly labelled and 24% called white.
    The second colour is now chosen per game (black or red, largest share among the non-white
    shirts): g6 → red, g1 and g5 → black (no change). Reddish shirts among rows labelled
    Unifacisa in g6: 9.4% → 2.8% (g1 0%). Paulistano mean tracked attackers 2.5 → 3.7, usable
    0 → 6; Unifacisa 12 → 9 (the 12 included misassigned Paulistano players). Split 0.1 not tuned.
- 2026-12-18, **ball round 3 on three Unifacisa home games (one arena): the gate is met.**
  - *Games.* g1 Brasília, g5 Botafogo (`dtcHtzfk8Ms`), g6 Paulistano (`3-JkZlh2mOY`), all in
    Arena Unifacisa, from the club's YouTube channel. Same pipeline as g1, no hand calibration:
    keyframes from the court-keypoint model (`scripts/kp_keyframes.py`; good fits in 241 / 235
    of 300 sampled frames). Unifacisa is the light team in all three.
  - *Count* (Unifacisa half-court possessions, ≥ 4 attackers and ball holder known, each ≥ 80%
    of settled time): round 2 ball model 19 / 15 / 11 = 45; round 3 20 / 13 / 12 = **45 of 174,
    gate 30 met**. Brasília 9 (was 10), Botafogo 8 (was 6), Paulistano 0 (see below).
  - *Round 3 model.* Trained on automatic labels from all three games plus the 233 balls
    Simon confirmed on g1, cross-fitted by half across games. Ball candidate (conf ≥ 0.3) in
    live frames, round 2 → 3: g1 66% → 78%, g5 73% → 80%, g6 71% → 79%. Mean ball-known share
    of the tracked Unifacisa possessions rises a little in every game (g1 0.775 → 0.79,
    g5 0.76 → 0.77, g6 0.70 → 0.71). So more ball found, but the possession count barely
    moves: what limits it now is the holder step (held / air / other), not finding the ball.
  - *g5 lost two usable possessions* (15 → 13) although the model improved there (more ball
    found, Botafogo 6 → 8). Of the 30 tracked Unifacisa possessions, 15 gained ball-known share
    and 8 lost some; the two that crossed the 80% line downwards were near it (0.83 → 0.78,
    0.81 → 0.70, the second because more of the time was called "in the air" instead of held).
    Threshold churn, not a weaker model; g1 shows the same (4 up, 3 down).
  - *g6 opponent barely tracked.* Paulistano averages 2.5 tracked attackers (0 possessions pass);
    Unifacisa there tracks fine (4.1). Not part of the gate, but defenders on Unifacisa's
    possessions in g6 need checking before coverage work. Points read from the scorebug:
    g5 102–88, g6 67–63; not yet checked against an official box score.
  - *Training note.* The round 3 run hit a CUDA out-of-memory in epoch 3 on the 8 GB laptop GPU
    and was resumed from `last.pt` (`ball_round.py train --resume`).
- 2026-12-17, **playbook milestones 1 and 2 on g1 (one arena): the gate is not met.**
  - *Count.* 12 usable Unifacisa half-court possessions out of 60, gate 30. Four or more
    attackers are tracked long enough in 38, the ball holder is known long enough in 17. So the
    ball is the main blocker; with a perfect ball the count could reach 38. "Known" counts an
    attacker holding the ball or the ball seen in the air. Positions filled in over gaps of up
    to 2 s count as tracked. State of the ball over live play: held by an attacker 50%, with
    somebody who isn't a tracked attacker 13%, in the air 7%, unknown 30%. The detector finds any
    ball candidate in 59% of live frames (41% at confidence 0.15 or more).
  - *The limits matter.* With the holder called known from probability 0.5 instead of 0.8 the
    count is 21; asking for 70% of the time instead of 80%, it is 17; both together 37. The gate
    stays as agreed; the clip review will show whether a lower probability is still right.
  - *How it got there.* An earlier version counted 2 to 3. What helped: ball candidates on every
    video frame instead of every third; jersey colour read only from the part of the torso that
    nobody covers (frames with more than five "white" players: 10% → 4%); players whose feet are
    behind the score graphic placed from their head. A look at the first review clips showed the
    ball called "in the air" while a defender or an untracked player held it; that is now its own
    state and doesn't count as known. All settings were chosen on g1 itself.
  - *Feet from the head.* Error against visible feet near the bottom of the picture: median
    0.53 m, p90 1.50 m (5,295 boxes of the second half of the video, constant fitted on the first half).
  - *Ids, simulated.* Clean NBA tracking (59 possessions) damaged by a simulated tracker: jumps
    per possession 38.4 raw, 1.98 after stitching, 1.37 after joining (players missed 60% of the
    time when covered; 92% of the positions kept). Perfect team labels, so a check of the step, not a video number.
  - *Possessions.* Both scores only ever change by 1, 2 or 3 and end 73–59, as reported in the
    press. Shot clock unreadable in 2.4% of samples. All 132 points were given to a possession;
    for that, the score graphic's delay (7 s) was measured on the same game. Per quarter
    (Unifacisa / Brasília): 19/19, 17/17, 17/17, 17/16. Comparison with the official box score:
    not done, the league site doesn't allow automated access.
- 2026-12-17, **how good must tracking be? (simulation)** Clean NBA tracking damaged one way at a
  time, share of ball screens still found relative to clean tracking (`scripts/damage_test.py`,
  463 half-court possessions of 3 games; strict rules 240 screens, recall-first rules 857). "Repaired" = short gaps
  filled and positions smoothed, as on video.

  | damage | strict: raw / repaired | recall-first: raw / repaired |
  |---|---|---|
  | none | 1.00 / 0.87 | 0.95 / 0.89 |
  | position noise 0.2 m | 0.05 / 0.83 | 0.87 / 0.87 |
  | position noise 0.4 m | 0.00 / 0.62 | 0.45 / 0.81 |
  | 10% of player time missing | 0.32 / 0.46 | 0.65 / 0.65 |
  | 20% of player time missing | 0.15 / 0.22 | 0.49 / 0.52 |
  | ball holder unknown 20% | 0.68 / 0.63 | 0.85 / 0.79 |
  | ball holder unknown 40% | 0.45 / 0.46 | 0.74 / 0.70 |
  | one id swap per 10 s | 0.96 / 0.84 | 0.94 / 0.89 |
  | **all together at about the gate's level** | 0.01 / 0.28 | 0.52 / 0.56 |

  Missing players hurt most; noise is repaired well. **Even a possession that just passes the gate
  keeps only about half of its ball screens** with today's rules, so passing the gate is
  necessary, not sufficient, for milestone 3.
- 2026-12-17, **court model in a second arena (g2, Mogi).** 15 game-view frames labelled by Simon
  from scratch (`kp-g2-test`), scored with `scripts/eval_keypoints.py --spec FIBA`, single
  frames without smoothing over time. No g2 frame was used in training.

  | model | fit | points found | court error median / p90 | < 0.5 m | PCK@10 px |
  |---|---|---|---|---|---|
  | `court_kp_v1` (public data only) | 14/15 | 86% | 0.34 / 0.50 m | 12/14 | 0.65 |
  | `court_kp_g1_snap` | 15/15 | 91% | 0.32 / 0.52 m | 13/15 | 0.65 |
  | **`court_kp_g1_snap_long`** | 15/15 | 92% | **0.30 / 0.77 m** | 12/15 | 0.66 |
  | hand labels themselves (floor) | 15/15 | – | 0.05 m | – | – |

  **The model works in Mogi's arena, but the g1 fine-tuning is not the reason**: against
  `court_kp_v1` the long model is better on 6 of 14 frames (median paired difference 0.01 m,
  95% CI -0.03 to 0.05). Mogi's white lines look like the public data; g1's floor didn't.
  Compared with g1 (0.23 m) the median is 0.07 m higher (CI -0.04 to 0.18: not a clear
  difference), but there are bad frames, which g1 did not have: 1.04, 0.84 and 0.66 m. The two worst
  are the same view, half-court line plus right basket.
  Limits: 15 frames of one game; error at labelled court points, not at players' feet.
  Label check: 4 points flagged. Two set to outside before scoring (`right_3pt_top` on
  g2_t06055, never dragged into place; `left_ft_center` on g2_t03070, on the image edge); two
  center-circle points kept, the model has no slot for them.
- 2026-12-17, **g1 re-mapped with the new court model, position error, first spacing numbers.**
  Detections and tracker ids are those of the 12-14 run. One game, one arena.

  **1. Re-map gate** (`scripts/compare_mappings.py`, thresholds in `configs/remap_gate.yaml`
  set before scoring): at least 95% of live frames with a court, and positions no jumpier.
  Passed. Compared on the same 164,648 person-steps of 0.1 s:

  | court mapping | live frames with a court | wobble median / p95 | steps faster than 10 m/s |
  |---|---|---|---|
  | camera tracker (`full_r1`) | 96.9% | 0.200 / 1.44 m | 8.3% |
  | **court model (`full_kp2`)** | **96.6%** | **0.186 / 1.12 m** | **5.7%** |
  | same, no smoothing over time | 96.6% | 0.198 / 1.23 m | 6.4% |

  Wobble = change of step between neighbouring frames, so it also contains box noise, track
  switches and real acceleration. The first attempt crashed on unusable fits, which led to
  three fixes: the view check and the smoothing no longer assume that the image center is on the court
  (false in g1's high framing), and fits from points that don't determine a court (the
  half-court line plus one) are rejected. The 12-16 court scores are unchanged by this
  (0.23 m on g1, 0.087 m on the public test split).

  **2. Position error at the feet** (`scripts/foot_error.py`). Reference: midpoint of the
  ankles from a body-pose model (`yolo26m-pose`, not trained by us), lowered to the floor and
  mapped with the hand-labelled court points. Median error 0.66 m. The court accounts for
  0.20 m; the rest is the foot point: the bottom of the box is systematically nearer the
  camera than the feet (median 0.59 m).
  Check with a known answer (`scripts/free_throw_check.py`): free-throw shooters stand on the
  rim line. Over 10 trips to the line (33 frames, picked by looking at the pictures) the
  pipeline puts them 0.40 m too near the camera (sd 0.17 m), and 0.40 m behind the line.
  The correction raises the foot point by 5.5% of the box height, a value taken from those
  free throws only: 0.66 → 0.30 m on the 21 test frames. The gate still passes with it
  (wobble 0.189 / 1.12 m, 5.7%).
  Limits: the ankle height above the floor is calibrated on the same free throws as the
  correction, so the 0.30 m is not fully independent; with other plausible ankle heights the
  uncorrected error is 0.55–0.74 m. Players with hidden ankles (30%) are not measured. The
  correction depends on the camera height, so another arena needs its own.

  **3. Spacing** (`plays/spacing.py`, `scripts/spacing.py`): mean distance between the five
  attackers, median per attack, then median over attacks (95% bootstrap interval):

  | team | attacks | usable time | spacing | area of the five |
  |---|---|---|---|---|
  | Unifacisa | 37 | 111 s | 7.7 m (7.2–7.9) | 52 m² (44–57) |
  | Brasília | 21 | 43 s | 7.7 m (7.1–8.2) | 51 m² (44–60) |

  No clear difference between the teams. Descriptive, not an accuracy number. The same code
  on an NBA tracking game (0021500492) gives 7.6 and 7.4 m, so the size is plausible.
  Limits: (1) only moments with exactly five tracked players per team count: 153 s of 2215 s
  tracked (7%), so this is a sample, possibly of the less crowded moments. (2) In 24 randomly
  drawn moments checked by eye (by Claude, not hand labels), 17 had exactly the right five
  attackers; the others had a missing, wrong or doubled player. Putting such errors into 29%
  of the NBA moments lowers the median by 0.2 m (one moment changes by about 0.7 m, so single
  plays are not reliable). (3) Distances between two players are off by 0.24 m (median,
  21 test frames, before the correction).
  (4) Who attacks comes from the basket each team attacks per half; the detected ball holder
  agrees in only 66% of moments (83% on the NBA game).

  **Team labels were the weak point.** With one team vote per track, 11% of detections were in
  a track whose local jersey color said otherwise (tracks jump between opponents). Tracks
  are now cut where the color changes for good (`team_split_window` in `configs/cv_track.yaml`):
  settled-side moments with five against five went from 1702 to 2387. Tracks are shorter in exchange (median
  5.6 s instead of 7.2 s after stitching).
- 2026-12-16, **court keypoints fine-tuned on automatic g1 labels: final scores.** Training
  labels are the camera homography snapped to the floor paint on 112 kp-g1 train frames, with
  no hand correction. Every run starts from `court_kp_v1` and trains on the public train split
  plus g1 frames (batch 8, 576 px); best.pt is chosen on the public validation split, never on
  g1. Test: 21 g1 frames labelled by hand from scratch (11 left-basket, 10 right-basket
  views), scored with `scripts/eval_keypoints.py --spec FIBA`. Errors are per-frame medians,
  over the frames with a fit.

  | model | g1 training frames | epochs | fit | points found | court error median / p90 | < 0.5 m | PCK@10 px |
  |---|---|---|---|---|---|---|---|
  | `court_kp_v1` | none | – | 8/21 | 28% | 0.72 / 2.59 m | 1/21 | 0.13 |
  | `court_kp_g1_snap` | 112 snapped, x2 | 32 (30 min cap) | 21/21 | 84% | 0.27 / 0.42 m | 20/21 | 0.69 |
  | **`court_kp_g1_snap_long`** | same | 200 (best 189; 5.7 h) | 21/21 | 86% | **0.23 / 0.38 m** | 21/21 | 0.74 |
  | camera tracker (`full_r1` cache) | – | – | 21/21 | – | 0.44 / 1.73 m | 12/21 | – |
  | hand labels themselves (floor) | – | – | 21/21 | – | 0.10 m | – | – |

  Pixels are on the 576x576 stretched image (10 px = 22 px across, 12.5 px down at
  1280x720), so they don't compare with the pre-label experiment below.
  **Long vs short run: no clear difference per frame** (long better on 10 of 21; median paired
  difference 0.006 m, bootstrap 95% CI -0.035 to 0.041). The long run is the one to use: it
  scores higher on the public validation split (pose mAP50-95 0.957 vs 0.950) and has no frame
  above 0.5 m. It beats the camera tracker on 18 of 21 frames.
  No loss on the public NBA test split (116 frames, run as a regression check): court error
  median 0.087 m for the long run, 0.108 m for the short one, 0.098 m for `court_kp_v1`.

  **Snapped vs hand labels** (ablation): the same 9 g1 frames, x10, 30 min cap (18 epochs).
  Scored on the 13 test frames neither run trained on; the other 8 test frames are training
  data here.

  | labels on the 9 frames | median px | PCK@10 px | court error median / p90 |
  |---|---|---|---|
  | snapped (`court_kp_abl_snap`) | 5.9 | 0.77 | 0.24 / 0.33 m |
  | hand (`court_kp_abl_hand`) | 3.9 | 0.78 | 0.23 / 0.29 m |

  Hand labels give smaller pixel errors (better on 11 of 13 frames; median paired difference
  1.7 px, CI 0.8 to 3.1) but no clear gain on the court (0.03 m, CI -0.01 to 0.04). One
  training run each, so run-to-run noise is not measured.

  **Limitations.** (1) **One arena, one game**: nothing here shows the model works in another
  gym, and the snap needs blue floor paint. (2) Only 21 test frames, from 5 stretches of the
  game. (3) The error is measured at labelled court points, not at players' feet. (4) The snap
  settings were tuned by eye on unlabelled frames that include the 13 later test frames; their
  labels did not exist yet. Label check on the 13 new frames: one stray point
  (`right_key_base_far`, g1_t05909) set to outside, five flagged points kept after a look at
  the image.
- 2026-12-15, **pre-label experiment on kp-g1 (court keypoints, g1 Unifacisa)**. Reference:
  Simon's hand labels of the first 10 frames of task `kp-g1` (8 val, 2 train), 122 points,
  the 3-point joins left out (see below) and the 5 points flagged by the label check set to
  outside (`scripts/kp_label_fix.py`; before that fix: 127 points, snap 10.6 px / 35% /
  60%, camera 21.6 px / 9% / 34%). Metric: pixel distance at 1280x720 between an
  auto-label and the hand label, over the points Simon labelled; a point a method does not
  predict counts as a miss in "within". `scripts/kp_autolabel.py`, settings in
  `configs/kp_labelling.yaml` (`autolabel`). Neither method reads the labels; the snap
  settings were tuned only on unlabelled frames (rows 15–148) and frozen before scoring.

  | method | points predicted | median error | within 8 px | within 15 px |
  |---|---|---|---|---|
  | camera-tracking homography (`full_r1` cache) | 94% | 20.9 px | 10% | 35% |
  | same, snapped to the floor-paint edges (`cv/line_snap.py`) | 94% | 10.5 px | 37% | 62% |
  | Claude vision (Opus 5.5) | not run: skipped by decision (no API setup) | | | |

  Noise floor: each hand label against a homography of the frame's other hand labels is
  7.6 px median, 53% within 8 px (blurry 720p stream; free-throw corners are inferred inside
  the blue paint). So 8 px is about the label noise itself. Snap per frame: median 5–17 px on
  the 9 frames it marks trusted, 37 px on the one it marks untrusted (paint-edge support
  0.33 < 0.5). Worst points: near corners and near 3-pt bases (24–34 px median, bottom right,
  partly under crowd and scoreboard); best: center circle (4–8 px).
  Label QA findings on the same 10 frames: the 3-pt joins sat 0.6–1.5 m past the geometric
  join in 9/10 frames (now ignored, not labelled); 3 points on the image border (clamped);
  the "swapped view" check falsely flagged 4 correct frames because the high g1 framing puts
  the image center 9–16 m beyond the far sideline (now probes at the labelled points).
- 2026-12-15, **g2 full game re-calibrated with `court_kp_v1`** (`scripts/kp_calibrate.py`:
  same detections and tracker ids as the 12-14 run, homography per frame from the keypoint
  model, smoothed within camera segments; then `scripts/cv_track.py` unchanged; training
  game, no ground truth: descriptive). Keypoint homography on 94.1% of 23,845 frames (90.3%
  fitted, 3.7% interpolated over ≤ 3 frames; 14 min on the RTX 5050) vs 98.8% "mapped" by the
  camera tracker (whose right half is suspect, see the note above). BoT-SORT + CMC + stitch:

  | calibration | segments (median) | tracks | median track | stable ids / 5 s (median) | ≥ 8 stable | windows | PnRs (strict) |
  |---|---|---|---|---|---|---|---|
  | camera tracker (12-14) | 73 (30 s) | 2101 | 7.3 s | 4 | 3.6% | 130 | 2 |
  | keypoints `court_kp_v1` | 163 (11 s) | 2693 | 5.6 s | 5 | 7.3% | 149 | 0 |

  Frames where the keypoint fit fails for > 0.5 s now cut segments, hence more and shorter
  segments and tracks; within 5 s windows more ids stay stable. The strict PnR counts (2 vs
  0) are too small to compare. Whether positions are *more correct* can only be measured with
  NBB keypoint labels (round-1 CVAT jobs). Output: `data/interim/cv/LntNlvW63Go/full_kp1/`.
- 2026-12-15, **court keypoint model `court_kp_v1`**: YOLO26m-pose fine-tuned on
  basketball-court-detection-2 v22 (610 train frames, 576 px, batch 8, 220 epochs in the
  1.75 h cap, local RTX 5050; `scripts/train_keypoints.py`). Ultralytics' validation pose
  mAP50-95 0.95. Public test numbers in the table above (validation split: 0.102 m median,
  fit 99.2%). Video frames are stretched to 576x576 before inference, like the dataset.
- 2026-12-15, **`court_kp_v1` on NBB video (training games, no ground truth: descriptive)**,
  200 random processed frames per game, FIBA court, fits that aren't a possible main-camera
  view rejected (`scripts/keypoints_on_video.py`). "Agreement" = median distance between the
  court positions the keypoint homography and the camera tracker give the same detected
  players' feet; neither is ground truth.

  | game (arena) | keypoint fit rate | left-basket views: fit / agreement median | right-basket views: fit / agreement median |
  |---|---|---|---|
  | g1 (Unifacisa) | 26% | 36% / 1.05 m | 20% / 0.97 m |
  | g2 (Mogi) | 90% | 89% / 1.27 m | 92% / **6.38 m** (1% of frames < 1 m) |

  On g2's right-basket views the two disagree by ~6.4 m, almost constantly. The overlays
  (`data/interim/eval/kp_v1_LntNlvW63Go/`) show the keypoint lines on the painted lines and
  the camera tracker's arc and key in the wrong place, which is consistent with the known
  issue: g2 has only left-side keyframes and the right half is reached by chaining. This is
  an eye check, not a measurement. On g1 the model mostly finds no keypoints: light wood,
  faint lines and a blue-painted key differ from the public NBA frames; the camera tracker
  is also visibly wrong on some g1 right-side views (overlay 30846). Before the plausibility
  filter, one g2 fit had 8 points and a 1 px residual but was folded (image center 112 m
  off the court); the filter rejected 8 g1 and 3 g2 fits out of 200 each.
- 2026-12-15, **stitching benchmark on simulated tracks (synthetic, not a CV number)**:
  SportVU game 0021500492, period 1 (23.5 min of tracking, 10 Hz), cut into 15 s segments;
  CV-like failures simulated by `tracking/simulate.py` (miss when within 0.8 m of another
  player with p = 0.3 or 0.6 per frame, 5% random misses, 0.25 m noise, a new id after a miss
  of ≥ 2 frames, 2% per-frame id swaps between close teammates); **team labels are perfect**
  in the simulation. Scored with the MOT harness (1 m radius), mean ± sd over seeds 0–2
  (`scripts/bench_stitch.py`, commit ee6ebf8):

  | occlusion miss p | tracks | IDF1 | MOTA | ID switches / min | pred ids per true id |
  |---|---|---|---|---|---|
  | 0.3 | raw | 0.774 ± 0.004 | 0.910 | 37.5 | 1.97 |
  | 0.3 | stitched | **0.950 ± 0.001** | 0.916 | 11.8 | 1.00 |
  | 0.6 | raw | 0.695 ± 0.006 | 0.868 | 69.0 | 3.07 |
  | 0.6 | stitched | **0.918 ± 0.005** | 0.876 | 14.3 | 1.01 |

  Stitching repairs restarts after misses; the remaining switches are mostly the simulated
  teammate swaps, which position-based stitching can't undo. On real CV tracks team labels
  are noisy and misses are longer, so expect less. Use: regression / tuning bench for
  `configs` of the stitcher, not a résumé number.
- 2026-12-15, **court keypoint layout check** (`scripts/check_keypoint_layout.py`, all 850
  labelled frames of `basketball-court-detection-2` v22): the export documents no point
  names; the layout was read from the template positions of invisible points and checked by
  fitting a homography (NBA court, RANSAC) on the 21 unambiguous points of each frame (838
  fits) and mapping every other labelled point to the court. Corners, key, free-throw line,
  center line and 3-pt baseline points land within 0.05 m of their NBA positions; 3-pt joins
  at x = ±9.97–9.99 m (NBA 10.00), 3-pt tops at ±5.40 (NBA 5.49). Points 6/26 are the basket
  (in the air; they land 1.3 m from the baseline) and points 12/14/18/20 lie on the sidelines
  at x = ±5.6, ~0.2 m from the NBA 28-ft hash marks (±5.79): both groups are left out of every
  fit. The dataset is NBA courts: median per-frame fit residual 0.029 m with NBA dimensions vs
  0.041 m with FIBA ones.
- 2026-12-14, **game-clock runs corrected**: runs now must be consistent in game order (period
  never decreases, clock never goes up within a period). Halftime highlight packages with their
  own scorebug were being counted as live play: g1 2331 → **2305 s in 80 runs (96% of 40 min)**,
  g2 2385 → **2366 s in 66 runs (99%)**; every quarter now has 567–594 live seconds. The
  full-game tracking runs above still include those ~20–26 s (not re-run).
- 2026-12-14, **recall-first PnR candidates** on g2 (live play, `det_r1` tracking,
  `configs/video_pnr.yaml`): 155 candidates in 39 live minutes (~4 per minute; 36 in 3P).
  Precision / recall pending Simon's ground truth for g2 3P. First version took views with the
  SportVU lineup rule (ids present ≥ 50% of a window, 5 per team) and produced 55: CV tracks
  are fragments, so CV views now take ids present ≥ 10%, up to 10 per team.
- 2026-12-14, **g1 full game, live play only** (`det_r1`, clock-running intervals from the OCR,
  ~10 Hz; training game, no ground truth): 96.9% of 23,291 frames mapped; best tracker
  BoT-SORT + CMC + stitching: 2179 tracks, median 7.4 s (per segment: 16 tracks, median 7.7 s);
  ball held 59% / air 10% / unknown 31%; 168 windows, **5 PnRs detected, 1 with all four roles
  ID-stable** (n = 5: not a rate). Full table in docs/STATUS.md.
- 2026-12-14, **g2 full game, live play only** (same setup, 60 fps at stride 6): 98.8% of 23,845
  frames "mapped" (suspect: only left-side keyframes, right half reached by chaining; unchecked);
  BoT-SORT + CMC + stitching: 2101 tracks, median 7.3 s (per segment: 26 tracks, median 7.2 s);
  ball held 54% / air 8% / unknown 39%; 130 windows, 2 PnRs, 0 ID-stable. Both games: 1 of 7
  PnRs stable; 7 PnRs in 80 min of live play vs ~40-50 per SportVU game → screen detection on
  CV output is the bottleneck.
- 2026-12-14, **detector round 1** (`det_r1`): fine-tuned from `det_public_v1`, 30 epochs, 1024
  px, on the public train split + the 80 corrected g1 frames (817 boxes) repeated 3x;
  checkpoint chosen on the public validation split (the g2 frames were not used for any
  choice). On the g2 validation frames it is **not measurably better** than the baseline
  (table above). The comparison is biased *towards the baseline*: 263 of the 271 g2 boxes are
  the baseline's own pre-labels accepted unchanged (Simon removed 18 player / 11 referee false
  positives and added 3 balls), so the baseline's boxes match the ground truth to the pixel
  (its mAP50-95 0.92 for players vs 0.87 for `det_r1`) and misses that weren't added can't
  count against it. Ball: 5 boxes, no conclusion possible. An unbiased validation needs boxes
  drawn without pre-labels (or a second annotator); the test games are still untouched.
- 2026-12-14, **game clock OCR** (template matching on the scorebug, no OCR library), g1 whole
  broadcast (8415 s, read at 2 Hz): clock readable in 54% of reads (the rest: replays,
  close-ups, ads -- no scorebug); clock-running time found 2331 s in 86 runs = 97% of a
  40-minute game; inside runs, reads deviate from a 1 s/s countdown by 0.21 s median, 0.5 s
  p95, none > 1 s (self-consistency, not accuracy against hand labels). g2 (7630 s, 60 fps,
  same templates): readable 56%, clock-running 2385 s in 69 runs = 99% of 40 min, deviation
  0.30 s median / 0.5 s p95, 1.2% of reads > 1 s off.
- 2026-12-13, **g1 tracking comparison** (training game, no ground truth: descriptive only, not
  résumé numbers). 15 min from 1500 s, stride 2 (~15 Hz), detector `det_public_v1`, camera
  tracking with LK chaining; `scripts/cv_track.py`. 20 camera segments (660 s mapped, median
  24 s); 2 flagged replays (6 s, 12 s), both real on the contact sheet. Stitching = Hungarian
  tracklet linking within a segment + ≤ 1 s gap interpolation. "5 s windows" = 5 s windows every
  2.5 s in non-replay segments; stable ids = player ids present ≥ 95% of the window (ideal 10).

  | tracker | tracks | median track | mean track | stable ids / 5 s window (median) | windows with ≥ 8 stable ids |
  |---|---|---|---|---|---|
  | IoU (baseline) | 1282 | 1.5 s | 3.9 s | 3 | 2.2% |
  | IoU + stitch | 587 | 5.6 s | 9.2 s | 5 | 12.6% |
  | ByteTrack (buffer 90) | 1005 | 2.0 s | 5.5 s | 3 | 2.2% |
  | ByteTrack + stitch | 584 | 6.4 s | 9.8 s | 5 | 12.2% |
  | BoT-SORT, no CMC | 1003 | 1.9 s | 5.4 s | 3 | 3.9% |
  | BoT-SORT, no CMC + stitch | 574 | 6.2 s | 9.8 s | 5 | 17.4% |
  | BoT-SORT + CMC (LK flow) | 922 | 2.0 s | 5.9 s | 3.5 | 3.9% |
  | **BoT-SORT + CMC + stitch** | **529** | **6.7 s** | **10.7 s** | **5** | **18.3%** |

  The ceiling is detection: median 8 of 10 players detected per frame. First CMC attempt
  (warp = differenced per-frame calibrations, affine part only) *doubled* the track count
  (1862): calibration jumps at keyframe re-matches (median 16 px vs 1.8 px between chained
  frames) and dropping the projective row (p90 37 px error). Fixed by taking frame-to-frame
  motion from LK optical flow and a least-squares affine fit.
  Ball holder (all variants): held 37%, air 5%, unknown 58% — the ball is detected in only 18%
  of frames (public-data detector; NBB ball labels come with round 1). Windows (pseudo-
  possessions): 25–27; on-ball screens detected: 0–1, so the PnR-window ID-stability metric
  can't be computed yet. Screen rule diagnosis: "screener within 1.5 m of the screenee's
  defender" holds in 1.3% of pair-frames (the screener and defender overlap in the image and
  one is usually missing), defender assignment exists 58% of the time; player speeds match
  SportVU (median 1.61 vs 1.55 m/s), so position noise isn't the blocker.
- 2026-12-13, replay rule on g1: the duplicate-footage rule flagged 3 free-throw setups (static
  camera, scoreboard visible) and caught no replay the scoreboard rule missed → off for NBB
  (`configs/cv_track.yaml`); NBB replays hide the scoreboard.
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
