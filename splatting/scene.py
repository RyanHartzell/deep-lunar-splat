"""Stage 1, `prepare`: a labeled MastCam clip + its Rosey bag + the landmark survey -> a metric scene directory.

Inputs (the labeler's "MastCam + Rosey bag + costmap" triplet):
  * clip dir         frames, raw camera_info, per-frame header stamps; annotations.json for the keyframe masks
  * MastCam bag      aligned depth (depth stream + depth_to_color extrinsics), found from clip.json
  * Rosey bag        /tf, mocap PoseStamped, /robot_description -> T_world_cam per frame (metric, mocap world)
  * survey dir       landmark bags (rocks / craters / flags in `world`): scene bounds, workspace crop, checks, BEV

Metric scale comes from the sensors, not from the optimisation: poses are mocap (metres, `world`), depth is the
RealSense's metric depth, and the survey lives in the same `world`. Nothing is rescaled; `check` measures how well
the three agree.

Output (`<out>/`):
    scene.json            camera (undistorted K at the training size), views (T_world_cam, flags), bounds,
                          landmarks + workspace polygon, TF chain, per-view depth-consistency residuals
    images/000000.jpg     undistorted RGB in the raw camera orientation, at the training size
    depth/000000.png      aligned depth in that camera, uint16 millimetres (0 = no return)
    seeds.npz             voxel-merged depth points: xyz, rgb, footprint, n_points, n_views
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from labeler import gt
from labeler.clip import Clip, read_session
from labeler.costmap import workspace_polygon
from labeler.depth import DepthSource
from labeler.landmarks import load_survey

from .geometry import (Undistorter, VoxelAccumulator, backproject, fill_small_holes, grow_polygon, point_in_polygon,
                       to_raw, zbuffer)

SCENE_JSON = "scene.json"


@dataclass
class PrepareConfig:
    clip: Path
    out: Path
    rover_bag: Path | None = None          # None: session.json, else the best-overlapping bag with /tf
    survey: Path | None = None             # None: session.json
    urdf: Path | None = None               # None: session.json, else /robot_description
    mocap_body: str | None = None
    marker_link: str | None = None
    camera_flipped: bool | None = None     # None: auto (yes for _r180 clips)
    base_correction_rpy_deg: list | None = None
    aliases: list | None = None            # extra identity TF edges ["a=b", ...], e.g. a URDF mount link = driver root
    scale: float = 0.5                     # training image size relative to the clip frames
    views: str = "all"                     # all | annotated | every:N
    max_range: float = 6.0                 # depth beyond this (m) is ignored (RealSense error grows ~z^2)
    min_range: float = 0.25
    voxel: float = 0.02                    # seed voxel (m)
    seed_stride: int = 2                   # use every n-th pixel of a view's depth for seeds
    crop_workspace: float | None = None    # drop seeds outside the flag polygon grown by this (m); None = keep all
    max_dt_ms: float = 12.0                # colour <-> depth header-stamp match tolerance
    # ---- input source ----
    source: str = "auto"                   # auto (video clip -> sfm, bag clip -> ros) | ros | sfm
    labels: Path | None = None             # labeled clip whose annotations.json gives the keyframe masks; None = clip.
                                           # Frames are matched by source index (video frame / bag message), so a
                                           # stride-250 label clip maps onto a stride-25 dense clip of the same video.
    # ---- sfm source (RGB only, COLMAP) ----
    sfm_camera_model: str = "OPENCV"       # one camera for the clip: OPENCV | OPENCV_FISHEYE | SIMPLE_RADIAL | ...
    sfm_mapper: str = "auto"               # auto (global if pycolmap has it) | global | incremental
    sfm_overlap: int = 10                  # sequential matching: each frame against the next N (+ quadratic)
    sfm_max_image_size: int = 1920
    sfm_min_track: int = 3                 # seed / depth points seen by at least this many frames
    sfm_max_error: float = 2.0             # ... with a mean reprojection error below this (px)
    align: str = "auto"                    # auto | tags | none: SfM frame -> survey `world` from labeled objects


@dataclass
class View:
    idx: int                 # scene view index (file stem)
    clip_idx: int            # frame in the clip
    stamp_ns: int
    T_wc: list               # 4x4 world <- raw camera
    has_depth: bool
    annotated: bool          # has at least one mask in annotations.json (a feature keyframe)
    depth_px: int = 0        # valid depth pixels at the training size
    residual_m: float | None = None   # median distance of its depth points to the other views' surface


@dataclass
class Scene:
    root: Path
    meta: dict
    views: list[View] = field(default_factory=list)

    @classmethod
    def open(cls, root: Path) -> "Scene":
        root = Path(root)
        meta = json.loads((root / SCENE_JSON).read_text())
        return cls(root, meta, [View(**v) for v in meta["views"]])

    @property
    def K(self) -> np.ndarray:
        return np.asarray(self.meta["camera"]["K"], float).reshape(3, 3)

    @property
    def size_wh(self) -> tuple[int, int]:
        return tuple(self.meta["camera"]["size_wh"])

    @property
    def clip(self) -> Clip:
        return Clip.open(Path(self.meta["clip"]))

    def T_wc(self, i: int) -> np.ndarray:
        return np.asarray(self.views[i].T_wc, float)

    def image(self, i: int) -> np.ndarray:
        bgr = cv2.imread(str(self.root / "images" / f"{i:06d}.jpg"), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def depth(self, i: int) -> np.ndarray:
        p = self.root / "depth" / f"{i:06d}.png"
        if not p.is_file():
            w, h = self.size_wh
            return np.zeros((h, w), np.float32)
        return cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0

    @property
    def label_clip(self) -> Clip:
        """The clip holding annotations.json (the scene clip itself unless prepared with --labels)."""
        return Clip.open(Path(self.meta.get("label_clip") or self.meta["clip"]))

    def mask_depth(self, i: int) -> np.ndarray:
        """Depth used to assign pixels to chunks: the dense cover depth of SfM scenes (whose depth/ is sparse),
        else the sensor depth."""
        p = self.root / "cover" / f"{i:06d}.png"
        if p.is_file():
            return cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        return self.depth(i)

    def seeds(self) -> dict[str, np.ndarray]:
        return dict(np.load(self.root / "seeds.npz"))

    def undistorter(self) -> Undistorter:
        cc = self.meta["camera"].get("colmap_camera")
        if cc is not None:
            from .sfm import colmap_undistort_maps
            K, Kn, m1, m2, wh = colmap_undistort_maps(cc, self.meta["camera"]["scale"])
            return Undistorter(K, np.zeros(4), Kn, wh, m1, m2)
        return Undistorter.from_camera_info(self.meta["camera"]["raw_camera_info"], self.meta["camera"]["scale"])

    @property
    def landmarks(self) -> list[dict]:
        return self.meta.get("landmarks", [])


def build_geometry(clip: Clip, tf_cfg: gt.TfConfig, aliases: list[str]) -> tuple[gt.ClipGeometry, dict]:
    """gt.build_geometry plus extra identity edges (e.g. `realsense_front_link=realsense_link`: the URDF's camera
    mount link and the root of the frames the RealSense driver publishes in /tf_static). The rig calibration
    (rig_calib.json next to the rover bag) is applied by gt.build_tf / gt.camera_model."""
    tf_cfg.aliases = list(dict.fromkeys(list(tf_cfg.aliases or []) + list(aliases or [])))
    g, info = gt.build_tf(clip, tf_cfg)
    cam = info["camera_frame"]
    if g.path(tf_cfg.world, cam) is None:
        comps = " | ".join(", ".join(sorted(c)) for c in g.components())
        raise LookupError(f"{info['path']}. Connected groups: {comps}. Tie the camera's group to the robot with "
                          f"--alias <urdf mount link>=<camera tree root> (e.g. realsense_front_link=realsense_link)")
    geom = gt.ClipGeometry(clip, g, tf_cfg.world, cam, gt.color_camera_info(clip), *gt.camera_model(clip, tf_cfg, info))
    info["valid_frames"] = int(geom.valid.sum())
    return geom, info


def frame_key(clip: Clip, i: int) -> tuple:
    """Identity of clip frame i in its source (video frame index / bag message index), so clips extracted from the
    same source with different strides can be matched frame by frame."""
    fr = clip.frames[i]
    if "video_idx" in fr:
        return ("video", int(fr["video_idx"]))
    if "bag_idx" in fr:
        return ("bag", int(fr["bag_idx"]))
    return ("stamp", int(fr["stamp_ns"]))


def _views_wanted(cfg: PrepareConfig, n: int, annotated: set[int]) -> list[int]:
    if cfg.views == "annotated":
        return sorted(i for i in annotated if i < n)
    if cfg.views.startswith("every:"):
        k = max(1, int(cfg.views.split(":", 1)[1]))
        return sorted(set(range(0, n, k)) | {i for i in annotated if i < n})  # keyframes are always kept
    return list(range(n))


def prepare(cfg: PrepareConfig, log=print) -> Scene:
    """Dispatch on the input: ROS bags with mocap poses + RealSense depth (`ros`), or RGB frames only, posed with
    COLMAP (`sfm`; any video clip, or a bag clip with --source sfm)."""
    clip = Clip.open(cfg.clip)
    src = cfg.source if cfg.source != "auto" else ("sfm" if clip.is_video else "ros")
    if src == "ros" and clip.is_video:
        raise ValueError("video clips have no rover TF / depth: use --source sfm (or auto)")
    log(f"prepare: {clip.root.name} ({'video' if clip.is_video else 'bag'} clip, {len(clip)} frames) via {src}")
    if src == "sfm":
        from .scene_sfm import prepare_sfm
        return prepare_sfm(cfg, log)
    return _prepare_ros(cfg, log)


def _prepare_ros(cfg: PrepareConfig, log=print) -> Scene:
    t_start = time.time()
    clip = Clip.open(cfg.clip)
    sess = read_session(clip.root)
    rover = cfg.rover_bag or (Path(sess["rover_bag"]) if sess.get("rover_bag") else None)
    survey = cfg.survey or (Path(sess["survey"]) if sess.get("survey") else None)
    urdf = cfg.urdf or (Path(sess["urdf"]) if sess.get("urdf") else None)
    out = Path(cfg.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "depth").mkdir(parents=True, exist_ok=True)

    # ---- poses: the labeler's TF chain (mocap -> URDF alias -> optical frame), at header stamps ----
    tf_cfg = gt.TfConfig(rover_bag=rover, urdf=urdf, mocap_body=cfg.mocap_body, marker_link=cfg.marker_link,
                         camera_flipped=cfg.camera_flipped, base_correction_rpy_deg=cfg.base_correction_rpy_deg)
    geom, tf_info = build_geometry(clip, tf_cfg, cfg.aliases or [])
    log(f"TF: {tf_info['path']}  ({tf_info['valid_frames']}/{len(clip)} frames with a pose, "
        f"camera {tf_info['camera_model']}, clock {tf_info['camera_time_offset_ms']:+.1f} ms, "
        f"base Δ {tf_info['base_correction_rpy_deg']})")
    for n in tf_info.get("notes", []):
        log(f"  {n}")

    # ---- keyframes: frames with masks in annotations.json ----
    ann_path = clip.root / "annotations.json"
    annotated: set[int] = set()
    if ann_path.is_file():
        annotated = {a["image_id"] for a in json.loads(ann_path.read_text())["annotations"]}
    want = [f for f in _views_wanted(cfg, len(clip), annotated) if geom.valid[f]]
    if not want:
        raise ValueError("no clip frames with a valid pose")

    # ---- camera: undistorted pinhole at the training size ----
    ci = gt.color_camera_info(clip)
    und = Undistorter.from_camera_info(ci, cfg.scale)
    Kn, (W, H) = und.K_new, und.size_wh

    # ---- depth: aligned to the colour camera, matched by header stamp ----
    depth = DepthSource(clip, color_info=ci)
    match = depth.nearest(want, max_dt_ns=int(cfg.max_dt_ms * 1e6))
    log(f"depth: {depth.topic} ({depth.extrinsics_source}); {len(match)}/{len(want)} views matched")
    by_idx: dict[int, list[int]] = {}
    for f, k in match.items():
        by_idx.setdefault(k, []).append(f)

    acc = VoxelAccumulator(cfg.voxel)
    view_pts: dict[int, np.ndarray] = {}   # small per-view subsample for the consistency check
    views: dict[int, View] = {}
    rng = np.random.default_rng(0)
    for vi, f in enumerate(want):
        views[f] = View(vi, f, int(clip.frames[f]["stamp_ns"]), geom.T_wc[f].tolist(), False, f in annotated)
        rgb = und.image(to_raw(clip.load_rgb(f), clip.rotation_deg))
        cv2.imwrite(str(out / "images" / f"{vi:06d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])

    t0 = time.time()
    for n, (k, _, d) in enumerate(depth.read(sorted(by_idx))):
        al = depth.align(d, stride=1)
        pts = al.pts[(al.pts[:, 2] >= cfg.min_range) & (al.pts[:, 2] <= cfg.max_range)]
        zb = fill_small_holes(zbuffer(pts, Kn, (W, H)), 3)
        for f in by_idx[k]:
            v = views[f]
            cv2.imwrite(str(out / "depth" / f"{v.idx:06d}.png"), np.round(zb * 1000).clip(0, 65535).astype(np.uint16))
            v.has_depth, v.depth_px = True, int((zb > 0).sum())
            T = geom.T_wc[f]
            pw, vv, uu = backproject(zb, Kn, T, stride=cfg.seed_stride)
            rgb = cv2.cvtColor(cv2.imread(str(out / "images" / f"{v.idx:06d}.jpg")), cv2.COLOR_BGR2RGB)
            z = zb[vv, uu]
            acc.add(pw, rgb[vv, uu], footprint=z * cfg.seed_stride / Kn[0, 0])
            sel = rng.choice(len(pw), min(len(pw), 4000), replace=False) if len(pw) else []
            view_pts[f] = pw[sel]
        if (n + 1) % 10 == 0 or n + 1 == len(by_idx):
            log(f"  depth {n + 1}/{len(by_idx)}  voxels {len(acc):,}  ({time.time() - t0:.0f}s)")
    seeds = acc.result()

    # ---- survey: landmarks, workspace polygon ----
    landmarks, workspace = [], np.zeros((0, 2))
    if survey:
        lms = load_survey(survey)
        landmarks = [l.to_dict() for l in lms]
        workspace = workspace_polygon(lms)
        log(f"survey: {len(lms)} landmarks from {survey} ({len(workspace)} flags in the workspace polygon)")
    if cfg.crop_workspace is not None and len(workspace) >= 3:
        keep = point_in_polygon(seeds["xyz"][:, :2].astype(np.float64), grow_polygon(workspace, cfg.crop_workspace))
        log(f"workspace crop (pad {cfg.crop_workspace} m): kept {keep.sum():,}/{len(keep):,} seeds")
        seeds = {k: v[keep] for k, v in seeds.items()}

    # ---- depth / pose consistency: each view vs the surface the *other* views saw ----
    _consistency(views, view_pts, seeds, cfg.voxel)
    res = [v.residual_m for v in views.values() if v.residual_m is not None]
    if res:
        log(f"multi-view depth consistency: median {np.median(res) * 100:.1f} cm, "
            f"p90 {np.percentile(res, 90) * 100:.1f} cm over {len(res)} views")

    np.savez_compressed(out / "seeds.npz", **seeds)
    xyz = seeds["xyz"]
    lo, hi = (np.percentile(xyz, 0.5, 0), np.percentile(xyz, 99.5, 0)) if len(xyz) else (np.zeros(3), np.zeros(3))
    meta = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "clip": str(clip.root.resolve()),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "rover_bag": tf_info.get("rover_bag"), "survey": str(survey) if survey else None,
        "urdf": str(urdf) if urdf else None,
        "tf": {k: tf_info.get(k) for k in ("path", "alias", "extra_aliases", "flipped", "urdf", "camera_frame",
                                           "camera_model", "camera_time_offset_ms", "base_correction_rpy_deg",
                                           "rig_calib_path")},
        "depth": {"topic": depth.topic, "extrinsics": depth.extrinsics_source},
        "camera": {"K": Kn.tolist(), "size_wh": [W, H], "scale": cfg.scale, "raw_camera_info": ci,
                   "clip_rotation_deg": clip.rotation_deg},
        "world_frame": "world", "units": "m",
        "bounds": {"lo": lo.tolist(), "hi": hi.tolist()},
        "n_seeds": int(len(xyz)), "landmarks": landmarks, "workspace": workspace.tolist(),
        "views": [asdict(views[f]) for f in want],
    }
    (out / SCENE_JSON).write_text(json.dumps(meta, indent=1))
    log(f"scene: {len(want)} views ({sum(v.annotated for v in views.values())} keyframes with masks), "
        f"{len(xyz):,} seeds, {W}x{H}, in {time.time() - t_start:.0f}s -> {out}")
    return Scene.open(out)


def _consistency(views: dict[int, View], view_pts: dict[int, np.ndarray], seeds: dict, voxel: float):
    """Median distance (m) from each view's depth points to seed voxels that at least two *other* views saw
    (voxels seen by >= 3 views, so dropping this view leaves >= 2). Large values = bad pose, time sync or depth."""
    from scipy.spatial import cKDTree

    multi = seeds["xyz"][seeds["n_views"] >= 3]
    if len(multi) < 100:
        return
    tree = cKDTree(multi)
    for f, p in view_pts.items():
        if len(p) < 50:
            continue
        d, _ = tree.query(p, distance_upper_bound=0.5)
        d = d[np.isfinite(d)]
        if len(d) > 0.2 * len(p):
            views[f].residual_m = float(np.median(d))


