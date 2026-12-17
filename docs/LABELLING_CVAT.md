# Labelling NBB frames in CVAT (local)

CVAT runs in Docker **on this machine only**: it listens on `127.0.0.1`, and the scripts
refuse any CVAT URL that isn't localhost. NBB footage and frames are never uploaded anywhere.

## 1. One-time setup (Windows, Docker Desktop + WSL2)

This is already done on Simon's laptop. Keep the steps for reinstalling.

1. **Start Docker Desktop** and wait until the status shows "Engine running".
2. **Get CVAT, pinned to a release.** It goes in a folder next to the repo, not inside it:
   ```powershell
   cd C:\Projetos
   git clone https://github.com/cvat-ai/cvat.git
   cd cvat
   git checkout v2.85.0
   ```
3. **Expose CVAT on localhost only.** Create `C:\Projetos\cvat\docker-compose.override.yml`
   (the default file listens on every network interface):
   ```yaml
   services:
     traefik:
       ports: !override
         - 127.0.0.1:8080:8080
         - 127.0.0.1:8090:8090
   ```
4. **Start CVAT.** The first run pulls about 3 GB of images and takes a few minutes:
   ```powershell
   $env:CVAT_VERSION = "v2.85.0"
   docker compose up -d
   ```
5. **Create an admin account** (already done: credentials are `CVAT_USERNAME` /
   `CVAT_PASSWORD` in `.env`). To do it by hand:
   ```powershell
   docker exec -it cvat_server bash -ic "python3 ~/manage.py createsuperuser"
   ```
6. **Log in:** open <http://localhost:8080> in Chrome. If you change the password in CVAT,
   update `CVAT_PASSWORD` in `.env`, because the scripts log in with it.

**Daily use:**
- Stop CVAT: `cd C:\Projetos\cvat; docker compose stop`
- Start it again: `$env:CVAT_VERSION="v2.85.0"; docker compose start`
- Labels live in Docker volumes and survive stop/start and reboots.
- **Never run `docker compose down -v`.** The `-v` deletes the volumes, and with them every label.

The label set (4 box classes plus the 33-point FIBA court skeleton) is in
`configs/cvat_labels_fiba.json`. `scripts/cvat_push.py` creates the `playread-nbb` project
with it automatically. To build it by hand: Projects → + → Raw → paste the file's contents.

## 2. How a round works

1. `scripts/prelabel_round.py` samples frames from one game and pre-labels them:
   - boxes from the detector;
   - court points projected through the camera-tracking homography.
2. `scripts/cvat_push.py` creates a CVAT task per folder and uploads the pre-labels.
3. You correct them in CVAT and mark each job **completed**.
4. Claude exports the annotations, retrains, and reports per-class errors.

Test games (Pato x Franca, Corinthians x Unifacisa) are never pre-labelled by a model trained
on them, and are never used for training or tuning.

## 3. Correcting boxes (task `r1-g1-boxes`)

Open the project `playread-nbb` → task `r1-g1-boxes` → job → the annotation view opens.

**What to box:**

| Label | What | Rule |
|---|---|---|
| `player` | every player **on the floor** (in play or standing on court) | Box the visible extent, head to feet. If more than half is hidden, still box it and tick *occluded*. |
| `referee` | the 3 referees | Same as player. The pre-labels often confuse refs and players: check the label. |
| `ball` | the game ball whenever any part is visible, including in a hand | Tight box around the ball only. Add missed balls: the detector misses many. |
| `rim` | the orange ring | Box the ring only (not the backboard or net), both baskets if visible. |

**Do not box:** bench players, coaches, crowd, staff, people on the sideline, players on the
replay graphics, or the scoreboard.

**Keys:**

| Key | Action |
|---|---|
| `F` / `D` | next / previous frame |
| `N` | draw a new box with the current label (click two corners) |
| `Del` | delete the selected box |
| `Ctrl+S` | save (save often) |

- **Change a label:** select the box and use the label dropdown in the right sidebar.
- **Fastest order on each frame:**
  1. Delete false boxes (crowd, bench).
  2. Fix labels (referee vs player).
  3. Fix sloppy boxes.
  4. Add missed players and balls.
  5. Add rims.
- **Expected time:** about 45–75 s per frame, about 1–1.5 h for 80 frames.

## 4. Correcting court points (task `r1-g1-keypoints`)

Each frame has one `court` skeleton with 33 points.
- Points projected outside the picture (or under the scoreboard) start as **outside** (hidden).
- The pre-labels come from camera tracking and are typically **10–40 px off (0.5–1.5 m)**, so
  most visible points need a drag.

**Naming (court-fixed, as seen from the main camera):**
- **left** / **right**: the basket on the left / right of the picture in the main camera view.
- **far** / **near**: the far sideline (top of the picture) / the sideline nearest the camera.

| Point | Where |
|---|---|
| `mid_far`, `mid_near` | half-court line meets the far / near sideline |
| `center` | center of the center circle |
| `cc_far`, `cc_near`, `cc_left`, `cc_right` | center circle meets the half-court line (far/near) and its leftmost/rightmost point |
| `*_corner_far`, `*_corner_near` | baseline meets far / near sideline |
| `*_key_base_far`, `*_key_base_near` | key (paint) side lines meet the baseline |
| `*_ft_far`, `*_ft_near` | key side lines meet the free-throw line |
| `*_ft_center` | middle of the free-throw line |
| `*_ft_circle_top` | point of the free-throw circle farthest from the basket |
| `*_3pt_base_far`, `*_3pt_base_near` | straight corner-3 lines meet the baseline |
| `*_3pt_join_far`, `*_3pt_join_near` | where the straight corner-3 line turns into the arc |
| `*_3pt_top` | top of the 3-point arc (on the line through both baskets) |

**Rules:**
- Put the point on the **middle of the painted line** at the intersection.
- **Visible but marked outside?** In the right sidebar, expand the `court` object, find the
  point and switch it back to visible, then drag it into place.
- **Can't place a point within about half a meter?** For example, an arc join that's hard to
  see, or a point hidden behind players. Set it to **outside**. Fewer accurate points beat
  many guessed ones.
- **Hidden by a player, but the lines make the position clear?** Place it and tick *occluded*.
- **The whole pre-label is shifted?** Drag the skeleton as a whole first (grab its frame), then
  fine-tune the points.
- **Points that matter most:**
  - baseline corners
  - key corners (at the baseline and at the free-throw line)
  - 3-point arc top and joins (these differ from NBA courts)
  - center circle and half-court points

**Expected time:** about 1.5–2 min per frame, about 1.5–2 h for 60 frames.

When a job is done: Menu → *Change job state* → **completed**, then tell Claude.

## 5. Court points from scratch (task `kp-g1`, 150 frames, no pre-labels)

This task exists to fine-tune the court-keypoint model on the Unifacisa arena, where it fits
only 26% of frames (docs/RESULTS.md). The frames have **no pre-labels**, so nothing a model
guessed can creep into the labels.

**Which frames:** 150 game-view frames from g1 (Unifacisa x Brasília), spread over the whole
game, at least 8 s apart and at least 5 s from the 60 frames of `r1-g1-keypoints`. Picked by
`scripts/kp_label_task.py` without any homography, from the run's game-view camera segments:
no replays, other-game inserts or close-ups. Three jobs of 50 frames.

**Per frame:**
1. In the left toolbar pick **Draw new skeleton**, label `court`, and drag a box over the
   visible floor. The 33-point template appears inside the box.
2. Drag each point you can see onto its line intersection (names and rules: section 4).
3. Switch every point that is not in the picture, or that you can't place within about half a
   meter, to **outside** (right sidebar, expand the `court` object). Points left where the
   template dropped them would become wrong labels.
4. Hidden by a player, but the lines make the position clear: place it and tick *occluded*.
5. One skeleton per frame. If a frame shows no usable court, draw nothing: it is skipped.
6. **Skip the four 3-point joins** (`*_3pt_join_far`, `*_3pt_join_near`): leave them
   *outside*. The arc meets the corner line almost tangentially, so the join can't be seen; on
   the first 10 frames they landed 0.6–1.5 m past it, on the visible curve. The export ignores
   them anyway (`export.ignore` in `configs/kp_labelling.yaml`).
7. **A point outside the picture is *outside*, never dragged to the edge.** CVAT keeps a
   point dragged past the edge on the border, where it looks like a real label.
8. **Free-throw corners on this floor:** the key and the free-throw circle are one blue shape,
   and the white free-throw line is barely visible. `*_ft_far` / `*_ft_near` are the corners
   where the blue key's side edge turns inward, about 0.65 m (key 4.9 m wide, circle 3.6 m)
   before the circle starts. If you can't see that corner, set the point *outside*.

At least 4 points that are not all on one line are needed for a frame to count. Six to ten
well-spread points are better (both key corners, the free-throw line, a baseline corner,
the half-court points).

**Time per frame (measured 2026-12-15):** about **2.3 min per frame** from scratch (Simon,
21 min for 9 timed frames of job 7, pauses included). All 150 frames would take about
**5.8 h**; job 7 (50 frames) about 2 h.

**Plan from 2026-12-15: only the test frames are labelled by hand.** Train frames get the
camera homography snapped to the floor paint (`scripts/kp_autolabel.py`), with no hand
correction. The 13 test (val) frames that weren't labelled yet are in their own task,
**`kp-g1-test`** (task 10, one job, no pre-labels; `scripts/kp_test_task.py`): about 30 min
at 2.3 min per frame. They are kp-g1 job 7 frames 37–38, job 8 frames 16–17, and job 9
frames 3–10 and 34; label them in `kp-g1-test`, not in kp-g1. With job 7's frames 0–7
that makes 21 test frames. Export the new task like kp-g1, with its own output folder
(`--out data/interim/datasets/nbb_kp_g1_test`).

When a job is done: Menu → *Change job state* → **completed**.

**Export** (Claude or you):
```powershell
uv run --no-sync python scripts/kp_label_export.py kp-g1 `
    --images data/interim/labelling/kp_g1/images --out data/interim/datasets/nbb_kp_g1
```
It writes a YOLO pose dataset in the model's 33-point layout. The center-circle and
free-throw-circle points have no slot in the model, so they are dropped there but kept in
`points_fiba.json`. It also writes `qa.csv`, which fits one homography per frame to your points
and lists frames to look at again:
- **off the fit:** a point more than 15 px from where the other points put it (a dragged or
  mislabelled point). Good labels on this 720p stream sit 5–7 px RMSE from one fit, so a
  tighter threshold flags almost every frame. The 3-point arc top is often flagged: it is
  hard to place sideways along the arc; check it, but a few pixels sideways are fine;
- **not a main-camera view:** the points only fit with left/right or far/near swapped (for
  example `left_*` names used on the right basket);
- **on the image border:** a point within 3 px of the edge (see rule 7).

Fix those frames in CVAT and export again; the train/val split (every 5th 4-minute block of
video is val) does not change between exports.

## 6. Second-arena test (task `kp-g2-test`, 15 frames, no pre-labels)

Done 2026-12-17 (docs/RESULTS.md). Task 11: 15 game-view frames from g2 (Mogi x Unifacisa, Mogi's arena), all four quarters, at
least 60 s apart and at least 10 s from any g2 frame of an earlier task (some of those were
pre-labelled). Every frame is a test frame: none is used for training or tuning. Rules are
those of section 5, with two differences on this floor:
- **Rule 8 does not apply.** The key is outlined in white, and its free-throw corners
  (`*_ft_far`, `*_ft_near`) are where the white lines meet. The blue disc is the free-throw
  circle; its edge farthest from the basket is `*_ft_circle_top`.
- **Two parallel lines run along each sideline.** The inner one is the straight part of the
  3-point line, the outer one the sideline. Corners are on the outer one.

```powershell
uv run --no-sync python scripts/kp_label_export.py kp-g2-test --all-val `
    --images data/interim/labelling/kp_g2_test/images --out data/interim/datasets/nbb_kp_g2_test
```
