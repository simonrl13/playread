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
