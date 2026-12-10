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

## Results
Every metric lives in [docs/RESULTS.md](docs/RESULTS.md).

## Setup
```bash
uv sync
cp .env.example .env   # add your keys
uv run pytest
```

## Data & rights
No footage, datasets or weights are stored in this repo. Game footage belongs to its rights
holders and is only used for analysis. See [SECURITY.md](SECURITY.md).

## License
TBD. Note: depends on `ultralytics` (AGPL-3.0).
