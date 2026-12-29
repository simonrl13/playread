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
- **NBB video (Phase 2):** downloaded with `yt-dlp` from public YouTube broadcasts: the
  official NBB CAIXA channel and the club's own channel (Basquete Unifacisa, which streams its
  games; g1 `Yft3KKokLs4` comes from there). Never from lnb.com.br. `yt-dlp` is
  installed as an isolated uv tool (`uv tool install yt-dlp`), not a project dependency.
  Stored under `data/raw/video/<video_id>/` (gitignored), used for analysis only, never
  committed or uploaded. Derived clips, annotated videos and tracking go to `data/interim/cv/`
  (gitignored). Labelling stays local (CVAT in Docker) unless Simon decides otherwise for cloud
  tools.
  Six full broadcasts are stored under `data/raw/video/`: four from the first rounds (2 train,
  2 test games) and two more Unifacisa home games from the club's channel (g5 `dtcHtzfk8Ms`,
  g6 `3-JkZlh2mOY`, added 2026-12-18), plus one NBB condensed video.
- **Detector weights:** `models/yolo26l.pt` / `yolo26m.pt` and the pose base
  `models/yolo26m-pose.pt` (added 2026-12-15, release v8.4.0, for the court-keypoint model;
  since 2026-12-17 also used as it is, on local frames, to locate players' feet)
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
  an optional extra (`uv sync --extra cv`); the core package doesn't need them. CI's `lint-test`
  job installs no extra; the `cv-cpu` job installs the extra without torch, torchvision,
  ultralytics and the CUDA wheels (see `.github/workflows/ci.yml`).
- pre-commit runs `gitleaks` (secrets) and `detect-private-key` on every commit, and
  `nbstripout` strips notebook outputs. Don't bypass with `--no-verify`.
- CI (GitHub Actions) uses only official actions (`actions/checkout`, `astral-sh/setup-uv`)
  pinned to full commit SHAs,
  `permissions: contents: read`, no secrets.
- Licenses: see [Licenses](#licenses) below.

## Anthropic API (pre-label experiment)
- Status: **not used** (decision 2026-12-15: no API setup). No frame has been sent.
- `scripts/kp_autolabel.py claude` sends kp-g1 frames (broadcast stills, no personal data
  beyond what the broadcast shows) to the Anthropic Messages API. It runs only when called by
  hand with a spend cap (`--max-usd`); usage and cost per call are logged next to the output.
- Credentials: `ant auth login` (stored by the Anthropic CLI under the user profile) or
  `ANTHROPIC_API_KEY` in the environment / `.env`; never committed, never printed.
- The `anthropic` SDK is not a project dependency: the command runs it with
  `uv run --with anthropic` (MIT-licensed, official SDK).

## Local labelling server
- `scripts/label.py` runs a stdlib HTTP server for hand-labelling. It binds to `127.0.0.1`
  only, rejects requests whose `Host` is not the local address (DNS-rebinding guard), and
  every API call needs a random per-session token (passed in the URL fragment, so it is not
  logged or sent as a referrer). Request bodies are capped at 64 KB and validated against
  fixed vocabularies; item keys are looked up, never used as paths.
- `scripts/video_pnr.py confirm`, `scripts/clip_review.py review` and `scripts/tap_actions.py
  tap` use the same guard; clips are served only by their listed key. `clip_review.py render`
  and `tap_actions.py render` call the local `ffmpeg` with a fixed argument list (no shell).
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
- **Derived footage on this machine:** scorebug crops (`clock/bug_crops.npz`), small player crops
  (`appearance/`), the ball yes/no pictures (`ball_check/*.jpg`) and the review and tapping
  clips (`clip_review/*.mp4`, `action_tap/*.mp4`), all under `data/interim/cv/<id>/` (a multi-game tapping set uses `data/interim/cv/<set>/`); ball training sets under
  `data/interim/datasets/`
  (gitignored). Same rules as the broadcasts: never committed, never uploaded.
- **League site (lnb.com.br): no automated access.** Its robots.txt excludes AI crawlers. A few
  pages were fetched on 2026-12-17 before that was checked; the copies were deleted and nothing
  from them is used. Official play-by-play or box scores only if Simon saves the page by hand.
- Game footage is owned by the league/broadcasters (NBB audiovisual rights are held by
  Sportradar). Use it for analysis and short demo clips only; never commit or redistribute
  full games.
- Published pictures (`docs/assets/`) are drawn from computed positions only: no broadcast frames.
- Tracking data is linked to identifiable athletes. If this becomes a product for clubs:
  LGPD (Brazil) / GDPR (EU) apply — data processing agreement with the club, store only what's
  needed, delete on request, no sharing between clubs.
- Reports for a club are confidential to that club.

## Licenses

Checked on 2026-12-15 against the installed packages, the weight files and the vendors' pages.
This is an engineering summary, not legal advice.

| Component | License | How it was checked |
|---|---|---|
| `ultralytics` 8.4.233 (detector, pose model, ByteTrack/BoT-SORT trackers) | **AGPL-3.0** | Package metadata (`License: AGPL-3.0`), bundled LICENSE file, [GitHub LICENSE](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) |
| `yolo26m.pt`, `yolo26m-pose.pt` (and `yolo26l.pt`) | **AGPL-3.0** | Each checkpoint stores `license: AGPL-3.0 (https://ultralytics.com/license)`; the release page states no other license |
| Weights we train with ultralytics (`det_r1`, `court_kp_v1`, ...) | **AGPL-3.0** per Ultralytics | Our `court_kp_v1/best.pt` carries the same license string; [Ultralytics](https://www.ultralytics.com/license): "All Ultralytics YOLO trained models fall under the AGPL-3.0 License by default." |
| `supervision` 0.33 | MIT | Package metadata |
| `opencv-python` 5.1 | Apache-2.0 | Package metadata |
| `torch` 2.11 | BSD-3-Clause | Package metadata |
| `lap` 0.5 | BSD-2-Clause | Package metadata |
| `requests` 2.34 | Apache-2.0 | Package metadata |
| Roboflow datasets (court keypoints, player detection) | CC BY 4.0 | Dataset pages; attribution if weights or images are published |

**Decision (2026-12-15): AGPL-3.0 is accepted for now**, because playread is a public portfolio
repo, not a product. **Revisit if commercialised**: before any club pays, pick one of the three
ways out below.

**Now (public portfolio repo):** fine. AGPL lets anyone use, study and modify the code, as long
as whoever distributes it, or serves it to users over a network, also offers the source.
Only `cv/detector.py` imports ultralytics.

**If playread becomes a paid product for a team or club**, AGPL-3.0 has two consequences:
- *Section 13 (network use):* clubs that use a hosted playread interact with the
  ultralytics-based program over a network. The complete source of that program, our code
  included, must be offered to them under AGPL. Clubs could share it, and so could competitors.
- *Ultralytics' own reading is broader:* an Enterprise License is "required if you want to use
  Ultralytics YOLO without open-sourcing your entire project". It names SaaS platforms, internal
  tools, R&D that isn't fully open, and "custom-trained or fine-tuned YOLO models in a
  proprietary or commercial setting". There are no public prices: quotes are per organization.

Three ways out, in order of cost to the code:
1. **Open-source the product under AGPL-3.0** and sell the service, data and support. No code
   change, but anyone may run their own copy.
2. **Buy an Ultralytics Enterprise License** before the first paying club. No code change.
3. **Replace ultralytics** behind the `cv/detector.py` interface:
   - [RF-DETR](https://github.com/roboflow/rf-detr): the `rfdetr` package and the Nano / Small /
     Medium / Large detection, segmentation and keypoint models are Apache-2.0. Its Atto /
     Femto / Pico / XL / 2XL detection models are under Roboflow's PML 1.0, which needs a paid
     add-on for commercial self-hosting. Use only the Apache-2.0 sizes.
   - the trackers come from ultralytics too: use the MIT ByteTrack in `supervision`;
   - retrain the detector and the court keypoint model. Under Ultralytics' terms the weights
     trained with ultralytics stay AGPL-3.0 and cannot be carried over; the labels can be.

Not checked: whether either license reaches outputs (tracking tables, reports). Ask a lawyer,
or Ultralytics, before charging anyone.

## If this becomes a web product (later)
- Auth on every endpoint; per-club data isolation (tenant id on every query).
- Upload limits + file type validation for videos; process in a sandboxed worker.
- No raw footage in public buckets; signed URLs with expiry.
