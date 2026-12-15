# CLAUDE.md — playread

Context for Claude Code. Read this fully before doing anything in this repo.

## What this project is

**playread** turns basketball game video into 2D tracking data (player + ball x,y on a court
diagram) and then into **scouting insight**: which actions a team runs and how it defends them.

- **First target league:** NBB (Brazil, FIBA rules). First "client" to demo for: Unifacisa
  (Campina Grande). NBA data is used only for development (SportVU) and comparison.
- **Positioning:** NBB clubs already get Synergy (play-type tags + video clips) from the league.
  playread does NOT compete with that. It adds the **spatial layer** Synergy doesn't give:
  positions, spacing, how a screen was defended, which set was run.
- **First product feature:** pick-and-roll (PnR) **defensive coverage detection** —
  drop / hedge(show) / switch / blitz(trap) / ice — per opponent, per ball handler.
- **Two goals, in this order:**
  1. A strong, *measured* computer-vision portfolio project (CV for European AI/ML roles).
  2. Something that can become a product if clubs care.

## Architecture (the one rule that matters)

Everything flows through a **single tracking schema**. Two producers, one consumer:

```
SportVU JSON (NBA 2015-16) ──┐
                             ├──► TrackingFrame table ──► plays/ (screens, PnR, coverage) ──► report/
Video → cv/ → tracking/ ─────┘        (court coords)
```

If the plays layer works on SportVU, it must work unchanged on CV output. Never let plays/
code depend on where the data came from.

### Tracking schema (`playread.data.schema`)
One row per entity per frame (pandas/parquet):

| column      | type   | notes |
|-------------|--------|-------|
| game_id     | str    | |
| frame       | int    | |
| t           | float  | seconds from game/clip start |
| entity_id   | str    | stable per player within a game; "ball" for the ball |
| team_id     | str    | real team id, or "ball" |
| jersey      | str?   | nullable until OCR works |
| x, y        | float  | **meters**, court coords, origin = center of court, x along length |
| z           | float? | ball height if known (SportVU has it; CV won't) |
| source      | str    | "sportvu" or "cv" |
| conf        | float? | detection/track confidence, 1.0 for sportvu |

Plus a `CourtSpec` (in `court/`) with `FIBA` (28 × 15 m, 3pt 6.75 m) and `NBA` (94 × 50 ft →
convert to meters, 3pt 7.24 m). NBB = FIBA. **Convert SportVU feet → meters on load.**

### Package layout
```
src/playread/
  data/      loaders (SportVU), schema, parquet IO, possession splitting
  court/     CourtSpec, drawing a court (matplotlib), homography helpers
  cv/        shot filter, detector wrapper, court keypoints, team clustering, jersey OCR
  tracking/  tracker wrapper, track cleanup, pixel→court projection → TrackingFrame
  plays/     screen detection, PnR detection, coverage classifier, set clustering
  report/    scouting report (HTML → PDF), top-down animations (mp4/gif)
scripts/     CLI entry points (thin; logic lives in src/)
notebooks/   exploration only — nothing important lives only in a notebook
tests/       pytest; plays/ logic gets real unit tests with synthetic trajectories
```

## Stack
- Python 3.11+, `uv` for env/deps (fallback: venv + pip). `ruff` + `pytest`.
- CV: `ultralytics` (YOLO26 — latest; YOLO11 as fallback), `supervision` (Roboflow: tracking
  utils, annotators, homography helpers), `opencv-python`.
- Data: `pandas`, `pyarrow`, `numpy`, `scipy`. Viz: `matplotlib` (court + animations).
- Datasets: Roboflow Universe — `basketball-court-detection-2` (33 court keypoints),
  `basketball-jersey-numbers-ocr`, plus a player/ball detection set. SportVU 2015-16 from
  `github.com/linouk23/NBA-Player-Movements` (see SECURITY.md for how to load it).
- Training compute: local GPU if available, otherwise Colab/Kaggle notebooks. Inference on a
  few games must run on a laptop GPU or Colab in reasonable time.

### ⚠️ Licensing — keep the detector swappable
`ultralytics` is **AGPL-3.0**, and so are the YOLO26 weights and any weights we train with it.
Accepted for now: this is a public portfolio repo, not a product (revisit if commercialised;
see SECURITY.md#licenses). If this becomes a closed SaaS, we need either an Ultralytics
enterprise license or a permissively licensed detector, e.g. RF-DETR. Only some RF-DETR sizes
are Apache-2.0: the `rfdetr` package and the Nano / Small / Medium / Large models. Atto,
Femto, Pico, XL and 2XL are under Roboflow's PML 1.0 and need a paid licence for commercial
self-hosting. So: all detector calls go through `cv/detector.py` behind a small
interface (`detect(frame) -> sv.Detections`). Nothing outside that file imports ultralytics.
`supervision` is MIT.

## Working rules for Claude Code
1. **Follow docs/ROADMAP.md phase by phase.** Don't start a phase until the previous phase's
   "done when" is true. If something in the roadmap is wrong, say so and propose an edit.
2. **Measure everything.** Every model/heuristic gets a number in `docs/RESULTS.md`
   (mAP, reprojection error in meters, ID switches, coverage accuracy vs hand labels).
   The CV line on Simon's résumé will only state numbers that are in RESULTS.md.
3. **Heuristics first, ML second** for plays/. Rule-based screen + coverage detection with
   tunable thresholds in a config, evaluated on hand-labeled examples. Only train a classifier
   once there are enough labels.
4. **Small, testable functions.** plays/ functions take DataFrames, return DataFrames/dataclasses.
   Unit-test them with synthetic trajectories (e.g. a fake drop coverage).
5. **Never commit data, video, or weights.** `data/`, `models/`, `*.mp4`, `*.pt` are gitignored.
   Footage rights belong to the league/broadcasters (see SECURITY.md).
6. **Config over constants.** Thresholds in `configs/*.yaml`, not hard-coded.
7. **Keep SECURITY.md current** whenever a dependency, data source, secret or external
   service is added.
8. Commit in small steps with clear messages. Ask before adding a heavy dependency.

## Domain cheat sheet (for plays/)
- **PnR:** a screener (S) sets a screen for the ball handler (BH). Defenders: BHD (on BH),
  SD (on S). Screen moment t0 = S stationary-ish within ~1.5 m of BHD, BH moving past.
- **Coverages** (judged in the ~2 s after t0, relative to screen point P and rim R):
  - *switch:* BHD ends up on S and SD on BH.
  - *drop:* SD stays between P and R, ≥ ~2.5 m deeper than P, doesn't touch BH.
  - *hedge/show:* SD steps to/above P level near BH (< ~2 m), then recovers to S.
  - *blitz/trap:* BHD and SD both within ~2 m of BH for ≥ ~0.5 s.
  - *ice:* (side PnR) BHD positions before t0 to deny the screen, forcing BH baseline. Phase 2+.
- FIBA court: 28 × 15 m, rim 1.575 m from baseline, 3pt 6.75 m (6.6 m in corners).

## Open questions (ask Simon if they block you)
- Local GPU? (determines whether training runs locally or in Colab)
- Which NBB games to use first — Unifacisa's next opponent, last 3–4 games.
