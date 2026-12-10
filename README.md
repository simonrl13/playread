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
TBD. Note: depends on `ultralytics` (AGPL-3.0).
