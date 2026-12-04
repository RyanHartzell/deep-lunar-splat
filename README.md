# Rosbag SAM 2 labeler

Label rocks, craters, and open-set "unknown" features in camera streams from ROS 2 Jazzy bags.
You prompt objects by clicking or drawing boxes, SAM 2.1 (transformers `Sam2VideoModel`) tracks them
through the clip, and the masks are saved as COCO RLE with each frame's bag timestamps, so the later
embedding / vocabulary pipeline doesn't need the bag.

## Setup (standalone)
The `labeler/` folder is self-contained: it imports nothing else from this repo. Copy the folder itself (it is a
Python package, so keep the name `labeler`) and run it from the directory that *contains* it.

```bash
# Python 3.10+ (tested on 3.12). Install torch for your CUDA first:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r labeler/requirements.txt
```

Runtime dependencies: torch + torchvision, transformers (SAM 2.1 `Sam2VideoModel`), huggingface_hub,
numpy, opencv-python, pillow, pycocotools (COCO RLE masks), rosbags, nicegui. No ROS install, no SAM 2 source install.
The first run downloads the chosen `facebook/sam2.1-hiera-*` checkpoint into the Hugging Face cache
(`~/.cache/huggingface`, or set `HF_HOME`); offline machines can pre-copy that cache. A CUDA GPU with bf16 support
is recommended (8 GB is enough, frames and tracking state are kept in CPU RAM).

## Run
```bash
python -m labeler               # http://127.0.0.1:8080, scans ./data/rosbags/, writes ./data/labels/ (relative to cwd)
python -m labeler --classes rock crater --model base-plus --bag-root /path/to/bags
python -m labeler --no-rotate   # don't rotate frames 180° (default rotates: our camera is mounted upside down)
python -m labeler --survey-root /path/to/surveys --survey /path/to/surveys/<layout> --urdf robot.urdf   # Costmap tab

# synthetic test bag (rocks + craters drifting, GT masks in data/rosbags/synthetic_lunar_gt/)
python -m labeler.synthetic data/rosbags/synthetic_lunar --frames 60
```

## Workflow
1. **Bag**: pick one under `--bag-root` or paste a path (dir with `metadata.yaml`, or `.mcap` / `.db3`), then click
   *Open bag*. Any `sensor_msgs/Image` (rgb8, bgr8, mono8/16, bayer, rgba) or `CompressedImage` topic works.
2. **Clip**: choose a message range + stride, then *Extract clip*. The estimate shows SAM 2's CPU RAM cost
   (~12 MB/frame), so keep clips to a few hundred frames. Re-opening the same range reuses the extraction.
   With *rotate 180°* on (the default), frames are rotated as they're extracted, so everything downstream
   (prompts, masks, COCO, mp4) is in the upright image. Rotated clip dirs end in `_r180`. Extraction also
   writes `clip.mp4`; *Write MP4* in the Clips card (re)writes it for an older clip.
3. **Label**: pick a class from the dropdown, or type a new class name and press Enter (it stays in the dropdown for
   later objects and clips this session). Then either
   - *New thing* (`n`): a countable object, its own instance (`#id`), e.g. one rock; or
   - *New stuff* (`t`): a region of an uncountable class (regolith, shadow, ...) with no instance. Add as many regions
     as you need (each gets its own prompts); on export all regions of a stuff class are merged into one mask per frame.

   Thing/stuff belongs to the class: the first object of a class sets it, and you can't mix the two in one clip.
   You can change or retype an object's class on its card, but only to a class of the same kind. On the frame: click = positive point, shift+click = negative,
   drag = box (a box works much better than one point for rocks with highlights). Only the selected object's
   prompts are drawn; every object's mask is. Each edit re-segments the current frame.
4. **Propagate** (`p`): tracks each *included* object (checkbox on its card) from all its prompted frames over
   its *frame range* (default the whole clip), then autosaves. Masks of excluded objects are left as they were;
   an object's masks outside its range are dropped. To fix drift, go to the bad frame, add points or a box there,
   and propagate again, e.g. with *active only* so just that object is re-tracked.
   - **Frame ranges**: for objects that are only in view for part of the clip (a forward-facing camera driving past
     them), set where it enters with `[` and where it leaves with `]` (or shift+click its row in the timeline);
     `x` clears the range. The range always grows to cover the object's prompts, and a prompt added outside it
     extends it. Saved per object as `frame_range` in `labels.json`.
   - **Object timeline**: heatmap of objects x frames under the frame view. Brightness = mask area, white ticks =
     prompts, hatched = outside the range, dimmed rows = excluded, top strip = objects per frame. Click a cell to
     jump to that frame and object. *all / none / active only / in view* set which objects propagate.

COCO category ids follow the order classes were first used in a clip (new ones are appended), so they can differ
between clips. Merge clips by category *name*.

Keys: `a`/`d` or arrows (shift = ±10), `n` new thing, `t` new stuff, `u` undo prompt, `p` propagate, `s` save, `m` masks on/off,
`[` / `]` range start / end at this frame, `x` clear range, `i` include / exclude the active object.

## Output (`data/labels/<bag>/<topic>/<first>-<last>_s<stride>/`)
| File | Contents |
|---|---|
| `clip.json` | bag, topic, `image_rotation_deg`, *raw* camera_info (K, D, P), per frame: `bag_idx`, header `stamp_ns`, `log_time_ns`, `frame_id` |
| `frames/000000.jpg` | decoded RGB frames (JPEG q95), rotated if `image_rotation_deg` = 180 |
| `clip.mp4` | the same frames, H.264 / yuv420p at the clip's real frame rate (ffmpeg; falls back to OpenCV mp4v without it) |
| `annotations.json` | COCO: `categories` (with `isthing`), `images` (with stamps), `annotations` (`track_id`, `category_id`, `isthing`, `tag`, RLE, bbox). Stuff annotations have `track_id: null`, one per (frame, class, tag) |
| `labels.json` | objects (class, tag), `category_kinds` (thing / stuff) + every prompt, so a session can be resumed or re-propagated |
| `masks/000000.png` | uint16 instance-id map, things only (0 = background, higher id wins overlaps) |
| `semantic/000000.png` | uint16 category-id map, things + stuff (0 = background, things drawn over stuff) |

camera_info describes the raw (upside-down) image. To project into a rotated clip, project with it and then map
`(u, v) -> (W-1-u, H-1-v)` (`prompts.rotate_uv_180`).

## Code
`bag.py` rosbags reading/decoding · `clip.py` extraction + layout · `store.py` labels/COCO · `sam2_tracker.py`
SAM 2 session · `prompts.py` prompt records, `PromptSource` interface, projection math · `app.py` NiceGUI ·
`costmap_tab.py` Costmap tab · `landmarks.py` survey bags · `costmap.py` costmap build / save · `tf.py` TF graph
(URDF, /tf, mocap) · `depth.py` depth decoding + alignment · `gt.py` landmark projection and seeding ·
`imu_calib.py` base-frame offset from the IMU.

SAM 2 notes: a transformers session only keeps clicks as conditioning when they're on frames that haven't been tracked yet, so
the tracker rebuilds tracking from the stored prompts for every preview or propagation. The cached frames are
reused, so this is cheap. bf16 autocast is on by default (~3x faster, same masks in tests; `--fp32` turns it off).

## Costmap tab: landmark surveys -> costmap + labels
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

**Seeding** adds one object per landmark (class `rock` / `crater` / `flag` / `unknown`, tag = landmark name,
frame range = the frames it is in view within *max range*) to the open clip and saves:
- *Backprojection → SAM 2 prompts*: a positive point at the projected landmark (and/or a box around its radius
  sphere / crater disc) on the nearest well-framed frame(s) (*keyframes / object*); with the occlusion check, frames
  where the aligned depth is well in front of the landmark are skipped. Then *Propagate* in the Label tab.
- *Depth → masks*: each frame's depth (`compressedDepth` png, raw 16UC1 / 32FC1, or `aligned_depth_to_color`) is aligned
  to the colour camera with the bag's `depth_to_color` extrinsics, z-buffered, and moved into the world. Points within
  a landmark's radius belong to it; for rocks / flags only those more than *min height* above the local ground (the
  median height of a ring just outside the radius), and only the largest blob. Written straight into the store (no SAM 2).
- *Depth → SAM 2 prompts*: the same masks give a box + most-interior point on the best keyframes, and SAM 2 does the rest.

Landmarks that already have an object (same class + tag) are skipped, or replaced if *existing objects = replace*.
