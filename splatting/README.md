# splatting: metric, language-queryable Gaussian splats from MastCam + Rosey bags

`python -m splatting <stage> ...` turns a labeled MastCam clip into a metric 3D Gaussian splat whose Gaussians also
carry a small latent feature (CLIP / SigLIP / DINOv2), so the scene can be rendered as RGB, depth, feature PCA or
text-query heatmaps, from the scene cameras or top-down on the costmap grid.

Metric scale comes from the sensors, never from the optimisation: poses are mocap (metres, `world`), depth is the
RealSense's metric depth, and the landmark survey is in the same `world`. `check` measures how well they agree.

`prepare` has two input sources (`--source auto` picks by clip type):

* **ros**: a MastCam clip + Rosey bag: mocap/TF poses, RealSense depth matched to colour by header stamp;
* **sfm**: a plain RGB video clip (GoPro MP4): COLMAP (pycolmap) poses and sparse points, scaled into `world` by
  matching labeled landmarks to the survey when possible (see *GoPro* below).

```
labeler clip (+ masks) ──prepare──► scene dir ──train──► model/chunk_*.pt ──render / bev / view
        rig_calib.json ──┘    └──features──► features/<name>/ ──train-features──► model/features/<name>/
```

Run everything from the repo root (it imports `labeler/` and `rigcalib/`). Install with the `splat` extra:

```
uv sync --extra splat             # gsplat, ninja, plyfile, scipy
uv add --optional splat viser     # only for `view` (interactive viewer)
```

gsplat JIT-compiles its CUDA kernels on first use (~2 min; `ninja` from the venv is put on PATH automatically).

## Stages

| stage | what it does | writes |
|---|---|---|
| `prepare <clip> <out>` | clip (+ Rosey bag or COLMAP) + survey → poses, undistorted frames, depth, seed points | `scene.json`, `images/`, `depth/`, `seeds.npz` (sfm: + `cover/`, `sfm/`) |
| `import-splat <ply> <out>` | a splat trained elsewhere (3DGS / SparseGS PLY + its COLMAP views) as a scene; Gaussians copied unchanged | `scene.json`, `images/`, `cover/` (splat depth), `partition.json` (1 chunk), `model/chunk_000.pt` |
| `partition <scene>` | (re)build the octree chunks (`train` does this on first use) | `partition.json` |
| `features <scene>` | one feature vector per (keyframe, mask) from a HF model → PCA latent targets; `--pool dense`: every patch token of every training view, no masks | `features/<name>/` |
| `train <scene>` | geometry + colour, chunk by chunk | `model/chunk_NNN.pt`, `model/train_config.json` |
| `train-features <scene> <name>` | per-Gaussian latent for one feature set, geometry frozen | `model/features/<name>/chunk_NNN.pt` |
| `render <scene>` | scene cameras: GT / RGB / depth / feature PCA / query grids + mp4, PSNR | `renders/<feature or rgb>/` |
| `bev <scene>` | top-down orthographic RGB / height / features, cell-aligned with the labeler costmap | `bev/` |
| `view <scene>` | interactive browser viewer (viser) | – |
| `check <scene>` | metric agreement: depth vs pose, render vs depth, splat vs survey | `check.json` |
| `info <scene>` | summary of a scene directory | – |
| `status <scene>` | progress / ETA / log tail of the latest (or `--run`) run | – |

Every stage except `view`, `info` and `status` logs to `<scene>/logs/<stage>_<timestamp>/` (see *Logs* below).

## Example: MastCam + Rosey bag, 2026-12-03 "sunflower" session

Session dir `/home/rose/data/perception-data/12032026/19-45-49/` holds `mastcam_bags_2026-12-03T19-48-05`
(colour + depth + depth→colour extrinsics), `roseybag_2026-12-03T19-48-05` (mocap `/FitRosey_passive/pose`, `/tf`,
`/robot_description`, `/imu/data`, odometry) and the survey is `costmap-calib-data/12032026`.

```bash
S=/home/rose/data/perception-data/12032026/19-45-49
CLIP=data/labels/mastcam_bags_2026-12-03T19-48-05/mastcam_front_color_image_raw_compressed/000000-017722_s120_r180
SCENE=data/splats/1203_sunflower

# 0. once per session: clocks + mount calibration (see rigcalib/README.md) -> $S/rig_calib.json
python -m rigcalib $S --alias realsense_front_link=realsense_link --marker-link mocap_1_link

# 1. clip -> metric scene. rig_calib.json next to the rover bag supplies Δ, the camera mount, the camera clock
#    offset, the realsense alias and the marker link, so no TF flags are needed.
python -m splatting prepare $CLIP $SCENE --rover-bag $S/roseybag_2026-12-03T19-48-05 \
    --survey /home/rose/data/perception-data/costmap-calib-data/12032026
#   -> "multi-view depth consistency: median 1.1 cm, p90 2.8 cm" (3.0 / 8.7 cm without the rig calibration)

# 2. geometry + colour (8 chunks, ~4 min/chunk at these settings on an 8 GB GPU)
python -m splatting train $SCENE --iters 7000 --sh-degree 2 --grow-grad2d 1e-4
python -m splatting status $SCENE --watch          # from another shell / over ssh

# 3. language features on the labeled keyframes, then the per-Gaussian latent
python -m splatting features $SCENE --model clip-b16 --pool crop          # -> features/clip-b16_crop
python -m splatting train-features $SCENE clip-b16_crop

# 4. look at it
python -m splatting render $SCENE --feature clip-b16_crop --query rock crater flag --views 10 70 130
python -m splatting bev $SCENE --feature clip-b16_crop --query rock --costmap <labeler costmap dir>
python -m splatting view $SCENE --feature clip-b16_crop                    # http://localhost:8080
python -m splatting check $SCENE
```

Quick sanity run: `train $SCENE --iters 1000` takes ~20 s per chunk (no densification: it starts at step 500 and
stops at 60% of `--iters`). To try settings on a few chunks first: `--chunks 2 6`.

Without a `rig_calib.json` the TF needs the flags the calibration would have supplied:
`--alias realsense_front_link=realsense_link --marker-link mocap_1_link --camera-flipped no`
(this bag's URDF already models the upside-down mount: the default `auto` would roll the camera a second time).

## Imported splats: open-vocabulary search on a splat trained elsewhere

Post-training feature injection for a splat we did not train (here the colleague's GoPro SparseGS from
`aligned_semantic_splats`): the Gaussians are imported as they are, then every Gaussian gets a small latent fitted to
dense SigLIP 2 tokens of all training views, with geometry frozen. Any text prompt is then scored by cosine similarity
at runtime.

```bash
BD=~/Downloads/aligned_semantic_splats
SCENE=data/splats/gopro_sparsegs
python -m splatting import-splat $BD/splats/plain/gopro_sparsegs_plain_world.ply $SCENE \
    --colmap $BD/colmap_world/gopro/sparse/0 --images $BD/colmap_world/gopro/images \
    --semantic $BD/colmap_world/gopro/semantic --clip data/labels/GOPRO__scan/video/000000-052160_s250_w1920 \
    --train-transform $BD/transforms/gopro_to_world.json --sh-fix inverse-rotation --rasterizer classic
#   -> render vs image PSNR: train 28.47 dB (182 views), test 26.84 dB (27 views)   (960x540; full res: 27.6 held out)
python -m splatting features $SCENE --model siglip2-b16 --pool dense       # 182 views, 32x57 tokens each, 768 -> 32 PCA
python -m splatting train-features $SCENE siglip2-b16_dense                  # ~2 min, geometry frozen
python -m splatting render $SCENE --feature siglip2-b16_dense --views 64 104 160 --query rock "metal truss"
python -m splatting view $SCENE --feature siglip2-b16_dense                  # mode "text cosine", any prompt
```

* `import-splat` copies means / log-scales / quaternions / logit-opacities / SH from the PLY into `model/chunk_000.pt`
  unchanged and stores how to render them in `scene.json` `"render"` (rasteriser, the 0.2-training-unit near cull,
  and `--sh-fix inverse-rotation` for that bundle's SH export bug, applied to view directions, not to the SH).
  mip-splatting PLYs (`filter_3D`) are rejected for now. Every 8th view is held out of feature training (`--holdout`).
* `--pool dense`: SigLIP tokens go through the attention-pooling head as if each were its only key (value path +
  MLP), the SigLIP analogue of MaskCLIP for CLIP, so each token lives in the text-aligned space. Targets are per-view
  latent maps (`dense/*.npy`); `train-features` fits every pixel the splat covers (bilinearly upsampled targets).
* Viewer mode **text cosine**: raw cosine between the decoded per-pixel feature and the prompt embedding (`Prompt
  template`, default "a photo of {}"), auto-ranged per frame (median to 99.5th percentile of covered pixels) or set by
  the sliders. **text query** keeps the model's calibrated score (tiny for single SigLIP tokens).
* Without fine-tuning this is qualitatively searchable, not a segmenter: distinctive things ("metal truss", "orange
  bucket", "white plastic sheet") localise well on held-out views; "rock" and "crater" mostly light up the sand.

## GoPro (MP4) clips: labeling only, no training yet

The labeler extracts and labels plain videos (`Source: video` on the start page, frames downscaled to
`--video-max-width`, default 1920), e.g. `/home/rose/data/perception-data/12032026/GOPRO/scan.mp4` →
`data/labels/GOPRO__scan/video/000000-052160_s250_w1920/`. Those clips give COCO masks (`annotations.json`) but
**`prepare` rejects them** ("video clips have no poses / depth"): the pipeline needs per-frame metric poses and
metric depth, and a GoPro has neither.

A GoPro path would need, in place of the mocap TF and RealSense depth:

1. **Poses**: structure-from-motion over the extracted frames (COLMAP / GLOMAP), imported as `scene.json` views.
2. **Metric scale and the `world` frame**: a similarity transform from the SfM frame to `world`, e.g. from the
   surveyed flags / rocks seen in the video (≥ 3 landmarks), so the result lines up with the costmap and MastCam
   splats.
3. **Seeds and depth supervision**: the SfM points as seeds; depth either dropped (`--lambda-depth 0`) or replaced
   by monocular depth aligned to the SfM points. The per-chunk pixel assignment (`partition.chunk_pixel_mask`)
   uses metric depth today and would need the rendered or SfM depth instead.
4. **Intrinsics**: the GoPro's lens is fisheye-like in wide modes; calibrate it or use Linear mode.

Everything after `prepare` (`train`, `features`, `render`, `bev`, `check`) works on any scene dir with that layout.

## Scene directory

```
<scene>/
  scene.json            camera (undistorted K at the training size), views (T_world_cam, keyframe flag, depth
                        residual), bounds, landmarks + workspace polygon, TF chain + calibration used
  images/000000.jpg     undistorted RGB, raw camera orientation, training size (--scale, default 0.5)
  depth/000000.png      aligned depth in that camera, uint16 mm (0 = no return)
  seeds.npz             voxel-merged depth points: xyz, rgb, footprint, n_points, n_views
  partition.json        octree chunks (core boxes, halo, views per chunk)
  features/<name>/      meta.json, segments.json, table.npy, codec.npz, latent.npy, targets/000000.png
  model/chunk_NNN.pt    per-chunk Gaussians (means, scales, quats, opacities, sh0, shN) + core mask
  model/features/<name>/chunk_NNN.pt    per-Gaussian latent (fp16) + "seen" mask
  renders/, bev/, check.json, logs/
```

Orientation: `_r180` clips (camera mounted upside down) store frames and masks rotated 180° for labeling;
`prepare` rotates them back, so the scene is in the **raw** camera orientation that camera_info and the depth
stream describe (renders of it look upside down). The CLIP encoder is fed upright crops regardless
(`features.extract`), and `view` rolls training-view jumps upright.

## Modules

| module | contents |
|---|---|
| `__main__.py` | CLI: argument parsing, per-run logging (`RunLog`), stage dispatch |
| `scene.py` | `prepare` (stage 1) dispatch by source; ros source: poses from the labeler's TF chain via `labeler.gt` (+ `rig_calib.json`), undistortion, depth matched to colour by header stamp, voxel seeding, multi-view depth consistency; `Scene` (read a scene dir), `PrepareConfig`, `View` |
| `scene_sfm.py` | sfm source of `prepare`: COLMAP over the clip, label tracks → survey alignment (or median-depth normalisation), undistorted frames, sparse SfM depth + coarse `cover/` maps, seeds from SfM points |
| `sfm.py` | `import_pycolmap` (preloads the CUDA 12 runtime from the venv's nvidia wheels), `run_sfm` (SIFT, sequential matching, global or incremental mapping), COLMAP camera undistortion, `umeyama`, `triangulate_rays`, `align_tracks` |
| `geometry.py` | `Undistorter` (plumb_bob → pinhole at the training size), `to_raw` (clip ↔ raw orientation), `zbuffer`, `backproject`, `VoxelAccumulator`, workspace polygon helpers |
| `partition.py` | adaptive octree chunks (`build_partition`, `Partition`, `Chunk`), view assignment, depth-based per-chunk pixel masks (`chunk_pixel_mask`), `frustum_visible` |
| `importer.py` | `import-splat`: PLY + COLMAP views → scene dir (Gaussians unchanged), splat depth for `cover/`, PSNR check |
| `features.py` | `Extractor` (any `transformers` CLIP / SigLIP / DINOv2 checkpoint; crop, MaskCLIP / attention-pooled patch, both, or dense tokens), `keyframe_masks` (COCO masks → training camera), `extract` (stage 2), PCA `Codec` (latent ↔ feature, text scoring) |
| `model.py` | Gaussian parameters (`init_params` from seeds), `render` (one gsplat call for RGB + latent + expected depth), chunk save / load, SSIM |
| `train.py` | `train_geometry` (stage 3: RGB L1 + SSIM + relative depth L1, gsplat `DefaultStrategy` densification under a VRAM-derived cap), `train_features` (stage 4: latent L1 to the mask targets, geometry frozen); both emit metrics |
| `render.py` | `SplatModel` (CPU-resident chunks, frustum-culled GPU gather), `render_views`, `render_bev` (orthographic, aligned to the nav2 costmap grid), `LatentPCA`, `TextScorer`, depth / heat colouring |
| `viewer.py` | `view`: viser server; modes rgb / depth / alpha / feature PCA / text query, training-camera frustums (click to jump), low-res while moving |
| `check.py` | `check`: depth-vs-pose residuals, render-vs-depth error, splat-vs-survey heights and rock relief |
| `runlog.py` | `RunLog` (console + `run.log` through a logging thread, `metrics.jsonl`, `meta.json`), `Sink` interface for other metric backends, `status` |
| `docker/` | CUDA image + compose services `splat` and `labeler` (repo bind-mounted, bag tree mounted at its host path) |

## Training details

* **Chunks.** The octree splits until a leaf holds ≤ `--max-seeds` (600k) seeds. A chunk trains on seeds in its
  core box grown by `--halo` (0.5 m) and on the pixels whose depth lands in the core box grown by `halo/2`, so it is
  never asked to explain another chunk's surface; afterwards only Gaussians inside the core are kept, so chunks
  merge without seams. Peak VRAM is set by the largest chunk.
* **Loss.** `(1-λ_ssim)·L1 + λ_ssim·(1-SSIM) + λ_depth·|d̂-d|/d + λ_scale·relu(max scale - 0.25 m)`, masked to the
  chunk's pixels; depth is the main regulariser with sparse views.
* **Densification.** gsplat `DefaultStrategy`, refine every 100 steps from step 500 to `0.6·iters`; `--grow-grad2d`
  (lower = more Gaussians), hard cap `min(--max-gaussians, VRAM-derived)` by dropping the least opaque.
* **Spherical harmonics.** `--sh-degree` (default 1: sparse views), raised one degree every 1000 steps.
* **Features.** Each Gaussian learns a `d`-dim latent (`--latent-dim`, default 16) by L1 against the PCA latent of
  the mask each keyframe pixel belongs to; decoded back through the codec for PCA colours or text scores.

Reference timings (8 GB GPU, 1203_sunflower, 640x360, 8 chunks): `prepare` 5–6 min; `train --iters 1000`
~20 s/chunk; `--iters 7000 --sh-degree 2 --grow-grad2d 1e-4` ~4 min/chunk, ~1.2–1.5 M Gaussians per chunk.

## Logs and progress

```
<scene>/logs/<stage>_<YYYYmmdd-HHMMSS>/   run.log (timestamped, line-flushed; Python warnings go here only)
                                          metrics.jsonl (start / chunk_start / step every 25 / chunk_end / end)
                                          meta.json (argv, config, pid, host, status: running|done|failed|interrupted)
<scene>/logs/latest -> newest run
```

```
python -m splatting status $SCENE            # chunks done, current step, loss / PSNR / N, ETA, log tail
python -m splatting status $SCENE --watch 30
tail -f $SCENE/logs/latest/run.log
```

`status` reports *died* when the run's process is gone without an end record (same host only). Another metric
backend (wandb, tensorboard) is one `runlog.Sink` subclass; see the `runlog.py` docstring.

## Viewer

`python -m splatting view $SCENE [--feature NAME] [--port 8080] [--max-side 960]` serves a viser page; over ssh,
forward the port (`ssh -L 8080:localhost:8080 ...`). It reuses `SplatModel.render_view`, so the same chunk streaming
as `render` applies. Feature modes appear once `train-features` has run.

## Docker

```
docker compose -f splatting/docker/compose.yaml build
docker compose -f splatting/docker/compose.yaml run --rm splat prepare $CLIP $SCENE ...
docker compose -f splatting/docker/compose.yaml up labeler       # http://127.0.0.1:8080
```

Clip and session files store absolute bag paths, so the bag tree is mounted at its host path (`PERCEPTION_DATA`,
default `/home/rose/data/perception-data`). gsplat kernels and HF checkpoints persist in volumes.
