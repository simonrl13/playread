# playread

**From game video to scouting report.** playread turns basketball footage into 2D tracking data
(players + ball on a court diagram) and detects how a team defends the pick-and-roll —
drop, hedge, switch, blitz — for opponent scouting in the NBB (Brazil).

> 🚧 Work in progress. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Pipeline
```
video → shot filter → detection (YOLO) → tracking → team clustering
      → court keypoints + homography → 2D tracking data
      → screen / pick-and-roll detection → coverage classification → scouting report
```
The plays layer is developed first on public NBA SportVU tracking data (2015-16), then runs
unchanged on tracking data produced by the computer-vision pipeline.

## Product design: candidates + human confirmation
On broadcast video, a fully automatic PnR detector loses most real PnRs: at the moment of
the screen the screener and the defenders overlap in the image, so one of them is usually
not tracked. playread therefore splits the job:

1. **Candidate detection (recall-first).** From the CV tracking, propose every moment that
   *could* be a ball screen, using partial information: the ball handler, a teammate close to
   them, and some defender nearby (`plays/candidates.py`, `configs/video_pnr.yaml`).
2. **Human confirmation.** A coach or analyst watches each candidate as a 6-second clip with
   the ball handler and screener marked, and presses *yes / no / unclear* (optionally the
   coverage) — `scripts/video_pnr.py confirm`. About 4 candidates per live minute.
3. **Coverage analysis on confirmed PnRs only**, from the four roles (BH, S, BHD, SD), with
   *unclear* when one of them is missing for more than 30% of the window.

Tracked for this design: candidate precision / recall against hand-marked PnRs, and the time
spent confirming per game. Later, a club's Synergy PnR clips (timestamps) can replace step 1
as the source of candidates.

## Results
Every metric lives in [docs/RESULTS.md](docs/RESULTS.md), with its date, data and commit. What is
measured so far (2026-12-17):

| Component | Result | Measured on |
|---|---|---|
| Court keypoints → homography | median court error **0.098 m** per frame (p90 0.148 m), homography found in 99% of frames; label noise floor 0.048 m | public NBA test split (116 frames) |
| Same model fine-tuned on automatically labelled NBB frames | median court error **0.23 m** per frame (p90 0.38 m), homography found in 21 of 21 frames; before fine-tuning: 8 of 21, 0.72 m; label noise floor 0.10 m | 21 hand-labelled frames of one NBB game (Arena Unifacisa, the arena it was fine-tuned on) |
| Same model in a second arena | median court error **0.30 m** per frame (p90 0.77 m), homography found in 15 of 15 frames; 3 frames above 0.5 m. Without the fine-tuning: 14 of 15, 0.34 m, so no clear gain from it here | 15 hand-labelled frames of one game in Mogi's arena, never used for training |
| Player position on the court (box → feet) | median error **0.66 m** (p90 1.01 m); 0.30 m with a correction learned from free throws | 124 players in the same 21 frames, against a body-pose model on the hand-labelled court. **One arena only** |
| PBP → tracking shot alignment | median abs. error 1.3 ft, 86.9% within 3 ft | 160 shots, 1 SportVU game |
| Player / ball detector (`det_r1`) | mAP50 player 0.95, referee 0.81, rim 1.00, ball 0.61 (only 5 ball boxes) | 20 NBB validation frames (one arena unseen in training); biased towards the baseline, see RESULTS |
| Possessions from shot clock, score and side of the court | points add up to the final score (73–59); in 61 of 64 score changes the team found attacking is the one that scored | one NBB broadcast, **one arena**; start and end times not checked by hand yet |
| Possessions tracked well enough to read the play | **12 of 60**; the goal was 30. Knowing who has the ball is the main blocker | same broadcast, one team's half-court possessions |
| Game clock OCR (scorebug) | clock-running time found: 96% / 99% of 40 min (after the 12-14 correction); reads within 0.5 s of a 1 s/s countdown (p95) | 2 NBB broadcasts; self-consistency, not hand labels |

Not measured yet (waiting for hand labels): coverage classifier accuracy, screen / PnR
precision and recall, court homography error beyond these two NBB arenas, tracking ID switches (the evaluation
harness is ready: `scripts/eval_tracking.py`), team clustering. Descriptive notes on
NBB video, like the keypoint model fitting 90% of frames in one arena and 26% in the other,
are in RESULTS.md and are not accuracy numbers.

## First basketball output: spacing
![Top-down clip of a Unifacisa attack with the spacing between the five attackers](docs/assets/spacing_g1.gif)

Average distance between the five attackers in half-court play, computed from one NBB
broadcast (Unifacisa x Brasília). In this game there is no clear difference between the teams.

![Spacing per attack for both teams](docs/assets/spacing_g1.png)

It covers 153 seconds of play, the moments in which the pipeline tracked exactly five players
per team; in a visual check of 24 of them, 17 had exactly the right five attackers. It is good enough for a
team average, not for judging a single play. Details and limits: [docs/RESULTS.md](docs/RESULTS.md).

## Next steps
1. **Playbook from video (one arena).** Reconstruct the plays Unifacisa runs in one game and show
   them top-down with the play's name and key moments (docs/ROADMAP.md, Phase 2c). Possessions,
   player ids and the ball holder are built, but too few possessions are good enough yet (12 of
   the 30 needed); finding the ball more often comes first.
2. **Find all ten players more often.** Only 7% of the tracked time has exactly five against
   five. Better team labels and fewer missed or doubled players would help spacing and
   pick-and-roll alike.
3. **Pick-and-roll coverage** on the new positions. Missed players at the screen and lost ids
   are still the bigger problem there.

## Setup
```bash
uv sync                 # core + dev (add --extra cv for the CV front end: torch, ultralytics)
uv run pre-commit install
cp .env.example .env    # add your keys
uv run pytest
```

## Try it (NBA SportVU, 2015-16)
```bash
# downloads the raw .7z into data/raw/sportvu/, writes reports/animations/<game>_event5.gif
uv run python scripts/animate_possession.py --game 01.01.2016.CHA.at.TOR --event 5
uv run python scripts/animate_possession.py --game 0021500492 --event 5   # by game id, once extracted
```

**mp4 output** needs [ffmpeg](https://ffmpeg.org/) on your `PATH` (GIF works without it):
```bash
winget install Gyan.FFmpeg     # Windows  (macOS: brew install ffmpeg; Ubuntu: apt install ffmpeg)
ffmpeg -version                # open a new terminal first, then check
uv run python scripts/animate_possession.py --game 01.01.2016.CHA.at.TOR --event 5 --out reports/animations/ev5.mp4
```

## Hand labels

Measured numbers need hand labels. The labelling tool is a local page that plays the tracking
data (play/pause/scrub/speed, motion trails), with predictions hidden while you label:

```bash
uv run python scripts/label.py --game 01.01.2016.CHA.at.TOR   # prints http://127.0.0.1:8765/#token=...
uv run python scripts/eval_labels.py --game 01.01.2016.CHA.at.TOR
```

- **possessions** mode: possession type, the moment the defense is set (`D`), every ball screen
  (`S`). Scores the possession classifier, the defense-set detector and ball-screen recall/precision.
- **pnr** mode: is it a real PnR, coverage (drop/hedge/switch/blitz/ice), outcome (BH shot,
  pass → shot + zone, roll/pop finish, switch → mismatch, turnover, reset).

## GPU
`uv sync --extra cv` installs PyTorch from the CUDA 12.8 wheel index (`cu128`) on Windows/Linux:
needed for Blackwell cards (RTX 50xx, `sm_120`). Check it with:
```bash
uv run python scripts/check_gpu.py   # prints GPU, arch, and runs a test matmul
```
Local GPU (RTX 5050, 8 GB) is for inference and small fine-tunes; bigger training runs go to Colab.

## Data & rights
No footage, datasets or weights are stored in this repo. Game footage belongs to its rights
holders and is only used for analysis. See [SECURITY.md](SECURITY.md).

## License
The repo's own license is not chosen yet. The CV front end depends on `ultralytics`, which is
**AGPL-3.0**, and so are its YOLO26 weights and, per Ultralytics, every model trained with it
(checked 2026-12-15: package metadata and the license string inside each `.pt` file).

- **Portfolio / research use:** fine as it is.
- **A paid product for a team or club:** either open-source the whole product under AGPL-3.0,
  buy an Ultralytics Enterprise License, or swap in a permissive detector (for example RF-DETR's
  Apache-2.0 sizes, with supervision's MIT ByteTrack) and retrain. Only `cv/detector.py` imports
  ultralytics, so the swap is local.

Details, sources and the license of every other dependency: [SECURITY.md](SECURITY.md#licenses).
Not legal advice.
