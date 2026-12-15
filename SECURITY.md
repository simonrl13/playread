# SECURITY.md — playread

Keep this file updated whenever a dependency, data source, secret or external service is added.

## Secrets
- API keys (Roboflow, Hugging Face, etc.) live only in `.env` (gitignored). `.env.example`
  lists the names with empty values.
- Never print keys in notebooks; clear notebook outputs before committing.
- If a key is ever committed: rotate it immediately, then rewrite history.

## Untrusted inputs
- **Model weights:** only load weights we trained or that come from official sources
  (Ultralytics, Roboflow). `.pt` files are pickles and can execute code. For raw
  `torch.load`, use `weights_only=True`.
- **SportVU data:** download the raw `.7z` files directly from the GitHub repo
  (`linouk23/NBA-Player-Movements`) and parse them with our own loader.
  **Do not** use the Hugging Face loader script that needs `trust_remote_code` / arbitrary code
  execution.
  `playread.data.download` only fetches `<MM.DD.YYYY.AAA.at.BBB>.7z` names (regex-validated) from
  that repo's fixed raw URL; `extract_archive` refuses any archive that isn't exactly one
  `<10 digits>.json` and extracts into a fresh `data/interim/sportvu/<game>/` directory.
- **Play-by-play (SportVU games):** CSVs from `sealneaward/nba-movement-data`
  (`data/events/<game_id>.csv`, MIT), fetched by `playread.data.download.download_pbp` from a
  fixed raw URL with a 10-digit game id; parsed with pandas as data only.
- **Downloaded videos/archives:** store under `data/raw/`, treat as data only, never execute
  anything from them. Extract archives into a fresh directory.
- **NBB video (Phase 2):** downloaded from the official NBB CAIXA YouTube channel with
  `yt-dlp`, installed as an isolated uv tool (`uv tool install yt-dlp`), not a project
  dependency. Stored under `data/raw/video/<video_id>/` (gitignored), used for analysis only,
  never committed or uploaded. Derived clips, annotated videos and tracking go to
  `data/interim/cv/` (gitignored). Labelling stays local (CVAT in Docker) unless Simon decides
  otherwise for cloud tools.
  Four full broadcasts (2 train, 2 test games) are stored under `data/raw/video/`.
- **Detector weights:** `models/yolo26l.pt` / `yolo26m.pt` and the pose base
  `models/yolo26m-pose.pt` (added 2026-12-15, release v8.4.0, for the court-keypoint model)
  come from the official ultralytics GitHub release (`github.com/ultralytics/assets`), AGPL-3.0
  like ultralytics itself; weights we train go to `models/runs/`.
  `models/` is gitignored.
- **Third-party datasets (Roboflow Universe):** check label quality and license before training.
  `scripts/fetch_roboflow.py` uses `ROBOFLOW_API_KEY` from `.env` **only to download public
  datasets**; it never prints the key or a URL containing it, accepts only https export links,
  and extracts archives into a fresh directory with a path-traversal check. Current sets
  (CC BY 4.0, attribution required if redistributed): `roboflow-jvuqo/basketball-court-detection-2`
  v22, `roboflow-jvuqo/basketball-player-detection-3-ycjdo` v18, stored in `data/raw/roboflow/`.
  NBB frames are never uploaded to Roboflow.

## Dependencies
- Pin versions in `pyproject.toml` / `uv.lock`. Review new dependencies before adding
  (maintenance, license, download count).
- Run `pip-audit` (or `uv pip audit` equivalent) before each release/tag.
- CV dependencies (`ultralytics`, `supervision`, `opencv-python`, and through them `torch`) are
  an optional extra (`uv sync --extra cv`); CI and the core package don't install them.
- pre-commit runs `gitleaks` (secrets) and `detect-private-key` on every commit, and
  `nbstripout` strips notebook outputs. Don't bypass with `--no-verify`.
- CI (GitHub Actions) uses only official actions (`actions/checkout`, `astral-sh/setup-uv`)
  pinned to full commit SHAs,
  `permissions: contents: read`, no secrets.
- Licenses: `ultralytics` is AGPL-3.0 (see CLAUDE.md — keep detector swappable before any closed
  commercial use). `supervision` is MIT.

## Local labelling server
- `scripts/label.py` runs a stdlib HTTP server for hand-labelling. It binds to `127.0.0.1`
  only, rejects requests whose `Host` is not the local address (DNS-rebinding guard), and
  every API call needs a random per-session token (passed in the URL fragment, so it is not
  logged or sent as a referrer). Request bodies are capped at 64 KB and validated against
  fixed vocabularies; item keys are looked up, never used as paths.
- Labels are written to `data/labels/<game_id>/*.jsonl` (gitignored, append-only). They are
  derived from licensed tracking data: keep them local unless the data terms allow sharing.

## CVAT (local annotation tool)
- CVAT v2.85.0 (official `cvat-ai/cvat` compose, pinned tag) runs in Docker from
  `C:\Projetos\cvat`, outside the repo. A `docker-compose.override.yml` binds it to
  `127.0.0.1:8080` only (the default binds all interfaces). See `docs/LABELLING_CVAT.md`.
- The admin account's credentials are `CVAT_USERNAME` / `CVAT_PASSWORD` in `.env` (generated
  randomly, never printed). `playread.cv.cvat_client` refuses any non-localhost CVAT URL, so
  frames and labels cannot be sent to a remote server by our scripts.
- `requests` (Apache-2.0, already a transitive dependency of ultralytics) is declared in the
  `cv` extra for the CVAT client.

## ultralytics runtime installs
- ultralytics pip-installs missing packages at runtime by default ("AutoUpdate"). That happened
  once (2026-12-12: `lap`, needed by its trackers) before we caught it. `cv/detector.py` now
  sets `YOLO_AUTOINSTALL=false` before importing ultralytics, and `lap` (BSD-2, linear
  assignment) is declared in the `cv` extra and locked in `uv.lock`. Any new requirement must
  go through pyproject review.

## AI-generated code
Much of this repo is written with Claude Code. Before merging:
- Read every diff. No unexplained `subprocess`, `eval`, `exec`, `pickle.load` or network calls.
- Paths come from config/CLI args; no shell string building with user input.
- Check that tests actually assert something (not just "runs without error").

## Data, rights and privacy
- Game footage is owned by the league/broadcasters (NBB audiovisual rights are held by
  Sportradar). Use it for analysis and short demo clips only; never commit or redistribute
  full games.
- Tracking data is linked to identifiable athletes. If this becomes a product for clubs:
  LGPD (Brazil) / GDPR (EU) apply — data processing agreement with the club, store only what's
  needed, delete on request, no sharing between clubs.
- Reports for a club are confidential to that club.

## If this becomes a web product (later)
- Auth on every endpoint; per-club data isolation (tenant id on every query).
- Upload limits + file type validation for videos; process in a sandboxed worker.
- No raw footage in public buckets; signed URLs with expiry.
