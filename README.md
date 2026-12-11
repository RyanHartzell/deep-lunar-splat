# deep-lunar-splat

Perception tooling for the lunar test bed: label rocks / craters in rover (MastCam) bags and third-party videos,
calibrate the rover's sensor clocks and mounts, and turn the labelled clips into metric 3D Gaussian splats that can
be queried by class or by free text. Four subprojects, each a `python -m <package>` CLI run from the repo root:

| package | what it does | entry point | docs |
|---|---|---|---|
| [`labeler/`](#1-labeler-rosbag--video-sam-2-labeler) | interactive SAM 2.1 labeler (NiceGUI) for ROS 2 bags and videos; Costmap tab (landmark surveys → nav2 costmap, TF, label seeding) | `python -m labeler` | below |
| [`rigcalib/`](#2-rigcalib-clocks-and-mounts-against-mocap) | per-session time offsets and mounts of IMU, odometry and MastCam colour / depth against the mocap body → `rig_calib.json` | `python -m rigcalib` | [rigcalib/README.md](rigcalib/README.md) |
| [`splatting/`](#3-splatting-metric-language-queryable-gaussian-splats-gsplat) | gsplat pipeline: metric splats from MastCam + Rosey bags (or GoPro SfM), per-Gaussian CLIP / SigLIP / DINOv2 latents, render / BEV / viser viewer; `import-splat` adds VL features to splats trained elsewhere | `python -m splatting <stage>` | [splatting/README.md](splatting/README.md) |
| [`semlift/`](#4-semlift-semantic-splat-pipeline-semlift-dvcyaml) | DVC pipeline: hloc SfM → mip-splatting / SparseGS → 2D-label lifting onto Gaussians → metric / cross-camera alignment; plus render-vs-label segmentation evaluation (`segeval`, `lifteval`) and foundation-model feature probes (`vlfeat`) | `dvc repro`, `python -m semlift.<module>` | below |

```
 ROS 2 bags / videos ──labeler──▶ data/labels/<clip>/ (COCO + masks) ─┬─▶ splatting prepare → train → features → train-features → render / bev / view
 rover bag ──rigcalib──▶ rig_calib.json ──(used by labeler + splatting)─┘
                                                                      └─▶ semlift (dvc repro): sfm → 3DGS → lift → align → world PLYs, videos, metrics
                                                         semlift / bundle PLY ──splatting import-splat──▶ open-vocabulary feature search
```

## Repository layout

```
labeler/          SAM 2 labeler + Costmap tab (self-contained; imports nothing else from this repo)
rigcalib/         sensor clock / mount calibration (uses labeler.gt, labeler.imu_calib)
splatting/        gsplat-based splatting pipeline (imports labeler/ and rigcalib/); docker/ = CUDA image + compose
semlift/          semantic-lift DVC stages + segeval / lifteval / vlfeat
dvc.yaml, params.yaml, tools.yaml, .dvc/   semlift pipeline definition, parameters, per-machine env paths
pyproject.toml, uv.lock   main env (labeler deps; `splat` extra for splatting / segeval / vlfeat)
requirements.txt  standalone pip requirements of the labeler
labels/           labelled clips kept in git (e.g. the held-out 2026-11-12 MastCam clips used as vlfeat anchors)
data/             git-ignored: labels, splat scenes, semlift work dirs, eval outputs
```

## Environments

* **Main env** (`.venv`, `uv sync`): labeler, rigcalib. `uv sync --extra splat` adds gsplat, ninja, plyfile,
  pycolmap-cuda12, scipy and viser for `splatting`, `semlift.segeval`, `semlift.lifteval` and `semlift.vlfeat`.
  Torch comes from the cu130 index configured in `pyproject.toml`.
* **Labeler only**, on another machine: `pip install -r requirements.txt` after installing torch for your CUDA.
* **semlift DVC stages** run in separate envs (hloc, mip-splatting, SparseGS, Depth-Anything-3) listed in
  `tools.yaml`; see [Environments](#environments-1) under semlift.
* **Docker**: `docker compose -f splatting/docker/compose.yaml build`, services `splat` and `labeler`.

Model weights come from the Hugging Face cache (`~/.cache/huggingface` or `HF_HOME`) and the torch hub cache;
set `HF_HUB_OFFLINE=1` on machines without network access once they are populated.

---

## 1. labeler: rosbag / video SAM 2 labeler

Label rocks, craters, and open-set "unknown" features in camera streams from ROS 2 Jazzy bags, or in plain videos
(third-party views of the test bed, not synced to rover data).
You prompt objects by clicking or drawing boxes, SAM 2.1 (transformers `Sam2VideoModel`) tracks them
through the clip, and the masks are saved as COCO RLE with each frame's bag timestamps, so the later
embedding / vocabulary pipeline doesn't need the bag.

### Setup (standalone)
The `labeler/` folder is self-contained: it imports nothing else from this repo. Copy the folder itself (it is a
Python package, so keep the name `labeler`) and run it from the directory that *contains* it.

```bash
# Python 3.10+ (tested on 3.12). Install torch for your CUDA first:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt   # the labeler's standalone requirements (repo root)
```

Runtime dependencies: torch + torchvision, transformers (SAM 2.1 `Sam2VideoModel`), huggingface_hub,
numpy, opencv-python, pillow, pycocotools (COCO RLE masks), rosbags, nicegui. No ROS install, no SAM 2 source install.
The first run downloads the chosen `facebook/sam2.1-hiera-*` checkpoint into the Hugging Face cache
(`~/.cache/huggingface`, or set `HF_HOME`); offline machines can pre-copy that cache. A CUDA GPU with bf16 support
is recommended (8 GB is enough, frames and tracking state are kept in CPU RAM).

### Run
```bash
python -m labeler               # http://127.0.0.1:8080, writes ./data/labels/ (relative to cwd)
python -m labeler --classes rock crater --model base-plus --bag-root /path/to/bags   # pickers start in bag-root
python -m labeler --video-max-width 1920 --prop-frames 30   # video downscale, default propagation window
python -m labeler --no-rotate   # don't rotate frames 180° (default rotates: our camera is mounted upside down)
python -m labeler --survey-root /path/to/surveys --survey /path/to/surveys/<layout> --urdf robot.urdf   # Costmap tab

# synthetic test bag (rocks + craters drifting, GT masks in data/rosbags/synthetic_lunar_gt/)
python -m labeler.synthetic data/rosbags/synthetic_lunar --frames 60
```

### Workflow
0. **Start page** (also the home button / title in the header): continue a session (every clip under
   `--labels-root`, newest first; click a row, or open a clip dir elsewhere), or start one from
   - *MastCam bag*: a ROS 2 bag;
   - *video*: one MP4 / MOV / MKV ... (no rover data, so the Costmap tab is disabled for it);
   - *MastCam + Rosey bag + costmap*: the MastCam bag, the rover bag (/tf, mocap pose, /robot_description; filled
     in from the sibling bag with the same start time), a landmark survey and optionally a URDF. The Costmap tab
     loads the survey and, when you open it on a clip, TF through that rover bag.
   Paths are typed with shell-like completion (Tab accepts the grey suggestion) or picked with the folder button.
   The setup is saved in each new clip's `session.json`, so reopening the session restores it.
1. **Source**: for a bag pick the image topic (any `sensor_msgs/Image` (rgb8, bgr8, mono8/16, bayer, rgba) or
   `CompressedImage`); for a video, frames are numbered from 0 and the first / last frames of the range are
   previewed. Sessions reopened from the start page offer *Load topics* to extract more clips from their bag.
2. **Clip**: choose a range (slider, or type *first* / *last*) + stride, then *Extract clip*. The estimate shows SAM
   2's CPU RAM cost (~12 MB/frame), so keep clips to a few hundred frames. Re-opening the same range reuses the
   extraction. With *rotate 180°* on (the default for bags; off for videos), frames are rotated as they're
   extracted, so everything downstream (prompts, masks, COCO, mp4) is in the upright image. Rotated clip dirs end
   in `_r180`. Video frames wider than *max width* (default 1920) are downscaled (dir suffix `_w1920`). Extraction
   also writes `clip.mp4`; *Write MP4* in the Sessions card (re)writes it for an older clip.
3. **Label**: pick a class from the dropdown, or type a new class name and press Enter (it stays in the dropdown for
   later objects and clips this session). Then either
   - *New thing* (`n`): a countable object, its own instance (`#id`), e.g. one rock; or
   - *New stuff* (`t`): a region of an uncountable class (regolith, shadow, ...) with no instance. Add as many regions
     as you need (each gets its own prompts); on export all regions of a stuff class are merged into one mask per frame.

   Thing/stuff belongs to the class: the first object of a class sets it, and you can't mix the two in one clip.
   You can change or retype an object's class on its card, but only to a class of the same kind. On the frame: click = positive point, shift+click = negative,
   drag = box (a box works much better than one point for rocks with highlights). Only the selected object's
   prompts are drawn; every object's mask is. Each edit re-segments the current frame.
4. **Propagate** (`p`): tracks the *included* objects (checkbox on its card; *all / none / active only / in view*
   above the timeline) over a **window** of frames: *frames* N (0 = to the clip's end) *forward*, *backward* or
   *both* ways from the current frame (`w` cycles the direction), shown as the dashed band on the timeline. Each
   object starts from its prompts inside the window and, with *seed from masks here* (on by default), from its mask
   on the current frame when it has no prompts there. Its masks inside the window are replaced; masks outside
   the window and of objects that weren't tracked are kept. Then it saves. So you can work in short stretches:
   prompt, propagate 30 frames, check them, fix a bad frame with a click (and propagate from there), or step to the
   last good frame and propagate the next 30 from its masks. With N = 0 and *both*, it is the old whole-clip
   propagation from all prompts.
   - **Object timeline**: heatmap of objects x frames under the frame view. Brightness = mask area, white ticks =
     prompts, dimmed rows = excluded, top strip = objects per frame. Click a cell to jump to that frame and object.

COCO category ids follow the order classes were first used in a clip (new ones are appended), so they can differ
between clips. Merge clips by category *name*.

Keys: `a`/`d` or arrows (shift = ±10), `n` new thing, `t` new stuff, `u` undo prompt, `p` propagate, `s` save, `m` masks on/off,
`w` window direction, `i` include / exclude the active object.

Older sessions load as before; the per-object `frame_range` they saved is ignored (and dropped on the next save).

### Output (`data/labels/<bag>/<topic>/<first>-<last>_s<stride>/`, videos: `data/labels/<dir>__<stem>/video/<first>-<last>_s<stride>[_w<width>]/`)
| File | Contents |
|---|---|
| `clip.json` | `source` (bag / video), bag + topic + *raw* camera_info (K, D, P) or video path, `image_rotation_deg`, per frame: `bag_idx`, header `stamp_ns`, `log_time_ns`, `frame_id` (bags) or `video_idx` + presentation time as `stamp_ns` (videos) |
| `session.json` | how the session was set up on the start page (mode; rover bag, survey, URDF) |
| `frames/000000.jpg` | decoded RGB frames (JPEG q95), rotated if `image_rotation_deg` = 180 |
| `clip.mp4` | the same frames, H.264 / yuv420p at the clip's real frame rate (ffmpeg; falls back to OpenCV mp4v without it) |
| `annotations.json` | COCO: `categories` (with `isthing`), `images` (with stamps), `annotations` (`track_id`, `category_id`, `isthing`, `tag`, RLE, bbox). Stuff annotations have `track_id: null`, one per (frame, class, tag) |
| `labels.json` | objects (class, tag), `category_kinds` (thing / stuff) + every prompt, so a session can be resumed or re-propagated |
| `masks/000000.png` | uint16 instance-id map, things only (0 = background, higher id wins overlaps) |
| `semantic/000000.png` | uint16 category-id map, things + stuff (0 = background, things drawn over stuff) |

camera_info describes the raw (upside-down) image. To project into a rotated clip, project with it and then map
`(u, v) -> (W-1-u, H-1-v)` (`prompts.rotate_uv_180`).

### Code
`bag.py` rosbags reading/decoding · `clip.py` extraction (bags + videos) + layout · `store.py` labels/COCO ·
`sam2_tracker.py` SAM 2 session · `prompts.py` prompt records, `PromptSource` interface, projection math · `app.py`
NiceGUI · `landing.py` start page · `pickers.py` path inputs (completion + folder browser) · `overlay.py` masks
burnt into `overlay.mp4` ·
`costmap_tab.py` Costmap tab · `landmarks.py` survey bags · `costmap.py` costmap build / save · `tf.py` TF graph
(URDF, /tf, mocap) · `depth.py` depth decoding + alignment · `gt.py` landmark projection and seeding ·
`imu_calib.py` base-frame offset from the IMU.

SAM 2 notes: a transformers session only keeps clicks as conditioning when they're on frames that haven't been tracked yet, so
the tracker rebuilds tracking from the stored prompts for every preview or propagation. The cached frames are
reused, so this is cheap. bf16 autocast is on by default (~3x faster, same masks in tests; `--fp32` turns it off).

### Costmap tab: landmark surveys -> costmap + labels
A *survey* is a directory of short bags, one per landmark, each with the landmark's position on `/pointcloud`
(`sensor_msgs/PointCloud` or `PointCloud2`, normally in `world`). The bag name gives the kind: names containing
`rock`, `crater` or `flag` (any case), anything else is `other`. The landmark is the median of its points; *spread*
(RMS distance from it) flags bad surveys. Surveys are found under `--survey-root`; `--survey` loads one on start.

**Costmap.** Rocks and craters (and flags, unless switched off) are discs with a per-kind radius, which each
landmark can override; landmarks can be excluded or re-typed in the list. Costs follow nav2's inflation layer
(254 inside a hazard, 253 within the robot radius, then `252·exp(-scaling·(d - robot radius))` out to the inflation
radius). The flags give the workspace: the polygon through them (ordered by angle around their centroid), grown or
shrunk by *workspace pad*, with everything outside it lethal / unknown / free. *Save costmap* writes
`<labels-root>/costmaps/<survey>/costmap.{png,yaml}` (nav2 map_server, `mode: scale`), `costmap.npy` (raw uint8
costs, 255 = unknown) and `costmap.json` (parameters + landmarks + your edits, restored the next time that survey loads).
Click the map to read a cost or select a landmark; the open clip's camera track and current view are drawn on it.

**TF for the open clip** (*Load TF for this clip*). Poses come from the rover bag next to the clip's bag that best
overlaps it in time (`/tf`, `/tf_static`, and `<body>/pose` PoseStamped topics), plus the URDF (`--urdf` or the field;
blank = `/robot_description` from the bag; moving joints are taken at zero). The mocap rigid body (a child of `world`,
e.g. `FitRosey_passive`) is tied to the URDF link it is mounted at with an identity alias (default: a link named like
`*mocap*` / `*optitrack*` / `*marker*`, preferring `*origin*`, e.g. `mocap_origin_link`); both can be picked by hand.
The status line shows the resolved chain, e.g.
`world ~> FitRosey_passive ≡ mocap_origin_link → base_link → realsense_link → front_link → front_color_frame → front_color_optical_frame`
(`~>` = moving edge, `≡` = alias). *Camera rolled 180° vs its TF frame* covers the upside-down mount when the URDF
doesn't model it (auto = yes for `_r180` clips, which is right for the current bags' TF); if projected landmarks
look point-mirrored in the preview, flip it. The preview shows the landmarks projected into the current frame
(outline ring at the landmark's radius) and, on demand, that frame's depth masks.

**Base correction** (TF card): a constant rotation Δ (roll, pitch, yaw in degrees) of the true `base_link` relative to
the designed one (mocap pose through the URDF), applied between the mocap body and the URDF so the cameras move with
it. `python -m labeler.imu_calib <rover bag>` estimates it: roll / pitch from gravity in the IMU on quasi-static
samples, yaw from straight-line driving (a wheeled rover moves along +x) with the IMU gyro as a cross-check, after
cross-correlating the IMU and mocap clocks. It also reports when the IMU's own mount disagrees with the URDF by a
multiple of 90° (it does on the 11/12 bags: about +86° about z) and corrects for it. This only measures the *base*; a
wrong camera mount in the URDF or a mocap pivot that isn't at the marker link is invisible to it, so check the
projection preview before keeping a correction.

**Seeding** adds one object per landmark (class `rock` / `crater` / `flag` / `unknown`, tag = landmark name) to the
open clip and saves:
- *Backprojection → SAM 2 prompts*: a positive point at the projected landmark (and/or a box around its radius
  sphere / crater disc) on the nearest well-framed frame(s) (*keyframes / object*); with the occlusion check, frames
  where the aligned depth is well in front of the landmark are skipped. Then *Propagate* in the Label tab.
- *Depth → masks*: each frame's depth (`compressedDepth` png, raw 16UC1 / 32FC1, or `aligned_depth_to_color`) is aligned
  to the colour camera with the bag's `depth_to_color` extrinsics, z-buffered, and moved into the world. Points within
  a landmark's radius belong to it; for rocks / flags only those more than *min height* above the local ground (the
  median height of a ring just outside the radius), and only the largest blob. Written straight into the store (no SAM 2).
- *Depth → SAM 2 prompts*: the same masks give a box + most-interior point on the best keyframes, and SAM 2 does the rest.

Landmarks that already have an object (same class + tag) are skipped, or replaced if *existing objects = replace*.

---

## 2. rigcalib: clocks and mounts against mocap

Time and geometry of every stream against the mocap rigid body, once per recording session (details, method and
the `rig_calib.json` schema: [rigcalib/README.md](rigcalib/README.md)):


```
python -m rigcalib <session dir> --alias realsense_front_link=realsense_link --marker-link mocap_1_link
```

writes `<session dir>/rig_calib.json` (next to the rover bag). Mocap header stamps are the reference clock
(`t_mocap = header.stamp + offset`); geometry is in the true rover body frame (+x forward, +y left, +z up).

- **Δ (base correction)**: IMU gravity → roll / pitch, straight-line driving direction from mocap → yaw.
- **IMU clock**: |ω| cross-correlation vs the differentiated mocap pose, refined on the ω vectors.
- **Odometry clock**: forward speed along the true +x and yaw rate vs mocap (also reports odometry scale factors).
- **Camera clock + mount**: depth-scaled visual odometry (LK tracks + depth + PnP) gives the optical frame's ω and v;
  |ω| sets the clock, ω_b = R_bc ω_c gives the mount rotation, R_bc v_c = v_b + ω_b × p_bc the lever arm (x, y).
  Depth shares the RealSense clock (colour/depth stamps pair within ~0.1 ms) and gets the same offset.

The labeler (Costmap tab) and `python -m splatting prepare` load it automatically when their rover bag sits next to
it: Δ, the measured camera mount (instead of the "camera rolled 180°?" guess), camera pose lookups at
`stamp + camera offset`, aliases and the marker link. Values set explicitly in the UI / CLI still win.
`labeler/imu_calib.py` remains the Δ estimator; `rigcalib/` (`sync.py`, `streams.py`, `estimate.py`) does the rest.

---

## 3. splatting: metric, language-queryable Gaussian splats (gsplat)

`python -m splatting <stage>` builds metric 3D Gaussian splats from labelled MastCam clips + Rosey bags (`--source
ros`: mocap / TF poses, RealSense depth) or from plain videos (`--source sfm`: COLMAP poses scaled to the survey).
Every Gaussian can also carry a small latent feature (CLIP / SigLIP / DINOv2, PCA-compressed), so the scene renders as
RGB, depth, feature PCA or text-query heatmaps, from the scene cameras, top-down on the costmap grid, or live in a
viser viewer. Metric scale comes from the sensors, never from the optimisation; `check` measures how well they agree.
Full stage reference, scene layout, training details and module table: [splatting/README.md](splatting/README.md).

| stage | what it does |
|---|---|
| `prepare <clip> <out>` | clip (+ Rosey bag or COLMAP) + survey → poses, undistorted frames, depth, seed points |
| `import-splat <ply> <out>` | a splat trained elsewhere (3DGS / SparseGS PLY + its COLMAP views) as a scene; Gaussians copied unchanged |
| `partition <scene>` | (re)build the octree chunks (`train` does this on first use) |
| `train <scene>` | geometry + colour, chunk by chunk |
| `features <scene>` | per-(keyframe, mask) features from a HF model → PCA latent targets; `--pool dense`: every patch token of every training view |
| `train-features <scene> <name>` | per-Gaussian latent for one feature set, geometry frozen |
| `render` / `bev` / `view` | scene-camera grids + mp4 and PSNR / top-down orthographic maps / interactive browser viewer |
| `check` / `info` / `status` | metric agreement / scene summary / progress, ETA and log tail of a run |

```bash
uv sync --extra splat                  # gsplat (JIT-compiles its CUDA kernels on first use, ~2 min), viser, ...

# MastCam + Rosey bag (2026-12-03 sunflower session)
S=/home/rose/data/perception-data/12032026/19-45-49
CLIP=data/labels/mastcam_bags_2026-12-03T19-48-05/mastcam_front_color_image_raw_compressed/000000-017722_s120_r180
SCENE=data/splats/1203_sunflower
python -m rigcalib $S --alias realsense_front_link=realsense_link --marker-link mocap_1_link
python -m splatting prepare $CLIP $SCENE --rover-bag $S/roseybag_2026-12-03T19-48-05 \
    --survey /home/rose/data/perception-data/costmap-calib-data/12032026
python -m splatting train $SCENE --iters 7000 --sh-degree 2 --grow-grad2d 1e-4
python -m splatting status $SCENE --watch
python -m splatting features $SCENE --model clip-b16 --pool crop
python -m splatting train-features $SCENE clip-b16_crop
python -m splatting render $SCENE --feature clip-b16_crop --query rock crater flag --views 10 70 130
python -m splatting bev $SCENE --feature clip-b16_crop --query rock --costmap <labeler costmap dir>
python -m splatting view $SCENE --feature clip-b16_crop          # http://localhost:8080
python -m splatting check $SCENE

# post-training VL features on an imported splat (GoPro SparseGS from the aligned bundle; Gaussians unchanged)
BD=~/Downloads/aligned_semantic_splats; SCENE=data/splats/gopro_sparsegs
python -m splatting import-splat $BD/splats/plain/gopro_sparsegs_plain_world.ply $SCENE \
    --colmap $BD/colmap_world/gopro/sparse/0 --images $BD/colmap_world/gopro/images \
    --semantic $BD/colmap_world/gopro/semantic --clip data/labels/GOPRO__scan/video/000000-052160_s250_w1920 \
    --train-transform $BD/transforms/gopro_to_world.json --sh-fix inverse-rotation --rasterizer classic
python -m splatting features $SCENE --model siglip2-b16 --pool dense
python -m splatting train-features $SCENE siglip2-b16_dense
python -m splatting view $SCENE --feature siglip2-b16_dense      # mode "text cosine": any prompt at runtime
```

Each run (except `view`, `info`, `status`) logs to `<scene>/logs/<stage>_<timestamp>/` (`run.log`, `metrics.jsonl`,
`meta.json`). Docker: `docker compose -f splatting/docker/compose.yaml run --rm splat <stage> ...`.

---

## 4. semlift: semantic splat pipeline (`semlift/`, `dvc.yaml`)

The labeler is the first stage. Its clip dirs are the input of the second half: SfM, 3D Gaussian splatting, **lifting the 2D
instance labels onto the Gaussians** (so a query for "rock" or "crater" highlights those instances in the RGB splat), metric
and ground-plane alignment of splats from different cameras, and a side-by-side comparison. Labelling stays interactive
(`python -m labeler`); everything after it is one DVC pipeline.

```
 labeler clip dir ──prepare──▶ prep ──sfm (hloc)──▶ colmap ──scene──▶ scene ─┬─depth (DA3)──▶ depth ─┐
 (params.yaml: datasets.*.clip)                                              ├─scale (ArUco tags)     │
                                                                             └────────────┬───────────┘
                                          train_mip / train_sparsegs  ◀───────────────────┘
                                                   │
                                          lift_* (2D masks → Gaussians) ─▶ query_* (highlighted PLY per class) ─▶ conops_* (video)
                                                   │
        ground (plane + metric scale of the reference) · align (src splat → reference, ArUco) · match (instance ↔ instance)
                                                   └──▶ world@mip / world@sparsegs (Z-up metres) · compare (video) · metrics (metrics.json)
```

### Run
```bash
# 1. label clips with the labeler (or reuse existing ones), then point params.yaml `datasets.<name>.clip` at them
#    (the clip dir must be inside the repo; the labeler writes data/labels/..., a symlink to it works)
# 2. edit tools.yaml: the Python env and repo locations on your machine
pip install dvc                  # any env, only drives the stages
dvc repro                        # everything (training is long; the GPU stages need ~24 GB for SparseGS on full-res video)
dvc repro lift_mip@gopro         # one stage and what it needs
dvc dag                          # the graph
dvc metrics show                 # coverage score, tag scale, ground plane, alignment, matches, labelled Gaussians
```
Each stage is `python -m semlift.<module>` and takes all parameters on the command line (`--help`), so any stage can be run
without DVC. Parameters live in `params.yaml` (thresholds, which datasets, the source/reference pair); machine paths in `tools.yaml`.

### Environments
The stages need different CUDA/Python stacks, so they run in separate envs listed in `tools.yaml`. They are **not** merged into
`pyproject.toml` (that file is for the labeler).

| `tools.yaml` | needs | used by |
|---|---|---|
| `hloc_py` | hloc, pycolmap, cv2 | prepare, sfm, scene, ground |
| `mip_py` + `mip_repo` | mip-splatting (torch, diff-gaussian-rasterization), plyfile, scipy, cv2 | train_mip, lift_mip, query_*, conops_mip, align, match, world, compare |
| `sparsegs_py` + `sparsegs_repo` | SparseGS (its own rasterizer) | train_sparsegs, lift_sparsegs, conops_sparsegs |
| `da3_py` + `da3_repo` | Depth-Anything-3, pycolmap, cv2.aruco, Python >= 3.9 | depth, scale, metrics |
| `crpnvs` | a checkout of [rose-crpnvs](https://github.com/RoSE-Lab-Admin/rose-crpnvs) (not vendored): `align.py`, `check_scale.py`, `compute_cs.py` | scale, align, world, metrics |

### Data layout (`data/` is git-ignored; DVC tracks it)
```
data/work/<dataset>/{prep,colmap,scene,depth,scale.json}      per camera
data/work/<dataset>/<mip|sparsegs>/{model,labels,query,scene,train.log}
data/work/<reference>/ground.json                             plane + metres-per-unit of the reference camera
data/align/{transform.json,aligned.ply,matches.json}          source -> reference frame
data/world/<variant>/<dataset>_query_<class>_world.ply        highlighted splats, both cameras, Z-up metres   <- open these
data/videos/*.mp4   metrics.json
```
`<run>/scene` holds symlinks only (images, sparse, depths); `lift`/`query` rebuild it, so a machine that pulled just the model and
the scene can still run them.

### What the stages assume
- **Mask format**: `masks/*.png` are uint16 instance ids (= `objects[].id` in `labels.json`), `semantic/*.png` class ids. Masks are
  undistorted together with the images (nearest neighbour).
- **Intrinsics**: `camera: known` reads K, D from `clip.json` (and mirrors cx, cy and flips p1, p2 when `image_rotation_deg` is 180,
  because K/D describe the raw sensor); `camera: self` (e.g. GoPro video) lets SfM estimate an OPENCV camera and undistorts afterwards.
- **Lifting**: each Gaussian centre votes in every labelled view for the mask instance under it if it is not occluded
  (depth-tested against the rendered, alpha-normalised depth); masks are eroded so boundaries do not vote. Large shallow, semi-transparent
  structures (craters) get few centre votes in sparse reconstructions, so crater highlights are patchier than rock highlights.
- **Metric scale / ground** come from the ArUco tags of the reference camera (`marker_size`, default 0.10 m) and a RANSAC plane through
  its sparse points. They are only as good as the tags: check `dvc metrics show` (`scale.*.scale_spread_pct`, `ground.plane_rms_cm`).
- **Alignment** uses the tags both cameras see (`align.log` lists them). With only two shared tags the match is thin; `match` therefore
  also checks it independently with instance centroids (`metrics.json: match.dist_cm`). rose-crpnvs' ICP refinement is skipped
  because it degraded the marker residual here, and mip-splatting's `filter_3D` is rescaled by this repo (rose-crpnvs does not).
- BAGS is not wired in. `splatting/` is a separate gsplat-based pipeline and the two share no code; `splatting import-splat`
  can load the splats this pipeline (or the aligned bundle) produces, to add per-Gaussian VL features after training.

### Segmentation of rendered views vs the labels (`semlift.segeval`)
Renders a **plain** (unhighlighted) trained splat from every training view that corresponds to a labelled frame, runs SAM 3
text prompts (`rock`, `crater`) on the renders and, as a control, on the source frames, and scores both against the label
masks. It is not a DVC stage: it runs in this repo's `.venv` (gsplat, transformers, pycocotools, pycolmap; nothing extra) and
uses the locally cached SAM 3 weights (`unsloth/sam3.1`).

```bash
# GoPro splat (camera: self, trained on all views). The GT is undistorted with the SfM camera, as build_scene did:
.venv/bin/python -m semlift.segeval --ply gopro_plain.ply --cameras data/work/gopro/mip/model/cameras.json \
    --clip data/labels/gopro --undistort data/work/gopro/colmap/sfm --out data/segeval/gopro
# mastcam splat aligned onto the GoPro frame (camera: known, trained with --eval -> 1 in 8 views held out):
.venv/bin/python -m semlift.segeval --ply mastcam_plain_aligned_to_gopro.ply --cameras data/work/mastcam/mip/model/cameras.json \
    --transform data/align/transform.json --clip data/labels/mastcam --llffhold 8 --out data/segeval/mastcam
```

| needs | why |
|---|---|
| `--cameras` `<run>/model/cameras.json` (or `scene/sparse/0`) | training-view poses, in the frame of the PLY the model wrote |
| `--transform` `align/transform.json` | only for a PLY that was moved after training (`aligned.ply`, `*_world.ply`: compose with `world/*_to_world.json`) |
| `--clip` the labelled clip | frames, `semantic/`, `masks/`, `labels.json`; image names = frame names (`--train-clip` if the splat used another clip of the same source, matched by `video_idx` / `bag_idx`) |
| `--undistort` / `--gt-dir` | labels must be in the training images' geometry: `known` clips are redone from `clip.json`; `self` clips need the SfM OPENCV camera (`colmap/sfm`) or the undistorted `scene/` dir |

Steps (`map → render → segment → metrics`) are cached in `--out`; `--redo <step>` recomputes. Outputs: `mapping.json` (view ↔
source frame ↔ label frame, pose, train / test), `render/`, `source/`, `gt/`, `pred_{render,source}.json` (COCO results),
`metrics.json`, `per_frame.csv`, `panels/` (source | render | GT | prediction).

Metrics per class and kind (render / source) and split (all / train / test): IoU, Dice, precision, recall at `--sem-thresh`
(0.3) on the semantic map (pixel = class of the highest-scoring instance covering it), **pixel AP** (threshold-free), and
**instance AP / AP50 / AP75** (COCO segm, pycocotools) against the label instances; `mIoU`, `mDice`, `pixel_mAP`,
`instance_mAP` average rock and crater. `unknown` pixels are ignored and `unknown` instances are crowd regions. Views are
rendered with the principal point at the image centre, as 3DGS / mip-splatting trained them; mip-splatting's 3D filter is
folded into the Gaussians and its 2D filter is gsplat's antialiased mode (`--kernel-size 0.1`; `0` = classic 3DGS rasteriser,
e.g. SparseGS). Gaussians nearer than 0.2 training units are culled, as the 3DGS rasteriser does in training (otherwise
unpruned floaters just in front of the cameras appear). `psnr.csv` holds render-vs-photo PSNR per view: check it first.
`metrics_border4.json` repeats the pixel metrics with a 4 px band around label edges ignored (`--ignore-border`).

#### The aligned world-frame bundle (`aligned_semantic_splats`, 2026-12)
Poses, PLYs and undistorted images / masks are all in one metric Z-up world frame, and image names are the label-clip frame
names, so no `--transform` and no undistortion are needed. The bundle's PLYs rotate the SH coefficients by Rᵀ instead of R;
`--sh-fix inverse-rotation` (with `--train-transform`, which also sets the 0.2 s near cull) corrects that at render time.
With it, held-out PSNR matches the bundle README to within 0.05 dB for all four models.

```bash
BD=~/Downloads/aligned_semantic_splats; CAM=gopro; M=mip; CLIP=data/labels/GOPRO__scan/video/000000-052160_s250_w1920
.venv/bin/python -m semlift.segeval --ply $BD/splats/plain/${CAM}_${M}_plain_world.ply --cameras $BD/colmap_world/$CAM/sparse/0 \
    --clip $CLIP --gt-dir $BD/colmap_world/$CAM --include-empty --llffhold 8 --kernel-size 0.1 \
    --train-transform $BD/transforms/${CAM}_to_world.json --sh-fix inverse-rotation --out data/segeval/${CAM}_${M}
# (SparseGS: --kernel-size 0)
# the colleague's lifted per-Gaussian labels, recovered from the highlighted PLYs and scored on the same views
.venv/bin/python -m semlift.lifteval --segeval data/segeval/${CAM}_${M} --clip $CLIP --plain $BD/splats/plain/${CAM}_${M}_plain_world.ply \
    --highlighted $BD/splats/highlighted/$M/${CAM}_query_{rock,crater}_world.ply --train-transform $BD/transforms/${CAM}_to_world.json
```
`lifteval` writes `metrics_lifted.json` (+ `_border4`), `per_frame_lifted.csv` and `pred_lifted/` label maps. Its default
rule (unlabelled Gaussians vote for background, opacity < 0.3 = background) with the 4 px band reproduces the colleague's
held-out IoU (GoPro mip-splatting: rock 0.818, crater 0.496 vs 0.82, 0.50).

### Foundation-model features of the label classes (`semlift.vlfeat`)
Same env as `segeval` (this repo's `.venv`, local weight caches only). Backbones: **DINOv2** ViT-S/14 + registers (torch hub
cache) at a 1036 px long side (74 x 42 patches for 16:9) and **SigLIP2** B/16 vision tower (HF cache) at 896 px (56 x 32,
interpolated position embeddings); `--res dinov2=1400` etc. for finer grids.

```bash
# a) mask-averaged features of every rock / crater instance -> anchors (class centroids), background prototypes,
#    PCA + t-SNE plots, separability stats  (optionally --exclude-segeval <dir> to keep evaluated test views out)
#    Built from the held-out, fully labelled 2026-11-12 mastcam clips in labels/ (--include-empty: their unannotated frames
#    are pure background); categories other than --classes (unknown, sun, artificial) are neither a class nor background.
.venv/bin/python -m semlift.vlfeat anchors --include-empty --out data/vlfeat/anchors --clip \
    labels/mastcam_bags_2026-11-12T22-42-34/mastcam_front_color_image_raw_compressed/000000-001017_s9_r180 \
    labels/mastcam_bags_2026-11-12T23-24-52/mastcam_front_color_image_raw_compressed/002264-004003_s9_r180
# b, c) per-patch cosine similarity of segeval renders (and source frames, the control) to the anchors -> per-pixel softmax
#    over {background, rock, crater} -> IoU / Dice / pixel AP / instance AP, exactly as segeval scores SAM 3
.venv/bin/python -m semlift.vlfeat eval --segeval data/segeval/gopro --clip data/labels/gopro \
    --anchors data/vlfeat/anchors --out data/vlfeat/gopro [--temperature 0.05]
```
`anchors` writes `<model>/{pca.svg, tsne.svg, embedding.png, anchors.npz, features.npz, stats.json}`; `stats.json` has the
anchor cosines and leave-one-out nearest-anchor accuracy. `eval` writes `<model>/{metrics.json, per_frame.csv, panels/}`
(`heat_*` = P(class) heatmaps) and `summary.json`; similarities are cached at patch resolution, so a different
`--temperature` only re-scores. The background logit is the max similarity over 8 k-means prototypes of unlabelled patches
(`--background mean` for a single background centroid); a softmax over rock / crater alone would force every pixel into a
class. Instance AP uses connected components of the argmax map, so touching instances merge: prefer pixel AP for this method.

**Pixel alignment.** Patch grids are coarse (DINOv2 ~26 px, SigLIP2 ~34 px per cell on a 1920 px frame), so `eval` upsamples
the similarity maps with a colour **guided filter** on the frame (default, `--guide-radius 16 --guide-eps 1e-4`; nearly free),
and `--shift N` (both `anchors` and `eval`) runs the backbone on N² sub-patch-shifted copies and interleaves them into an N×
denser grid (N² × backbone cost). On the source frames of the labelled GoPro clip (207 frames, held-out anchors):

| | rock IoU | rock pixel AP | rock instance AP | mIoU |
|---|---|---|---|---|
| DINOv2, bilinear | 0.268 | 0.633 | 0.019 | 0.157 |
| DINOv2, guided r16 | 0.303 | 0.655 | 0.050 | 0.174 |
| SigLIP2, bilinear | 0.193 | 0.351 | 0.008 | 0.102 |
| SigLIP2, guided r16 | 0.225 | 0.375 | 0.019 | 0.116 |
| SigLIP2, `--shift 2` + guided r16 | 0.254 | 0.441 | 0.032 | 0.132 |

Larger radii (one cell) raise IoU a little more but lower pixel AP. Crater scores barely move: their errors are
crater-vs-background confusion, not boundary placement. MastCam 12/03 shows the same ordering with smaller gains.

**SAM 3 prompts** (`segeval`) are text only: each `--classes` name ("rock", "crater") is the prompt; no boxes, points or
exemplars are given.
