"""Surveyed landmarks -> the clip's colour frames, two ways.

1. Backprojection (no depth needed): each landmark point is projected through TF + camera_info into every frame.
   An object is seeded per landmark with a positive point (and optionally a box around the landmark's radius
   sphere / crater disc) on its best frame(s), and its frame range set to the frames where it is in view, so
   SAM 2 propagation is limited to those. Optional occlusion check against the depth stream.
2. Depth: each frame's depth is aligned to the colour camera and moved into the world. Points within a landmark's
   radius (horizontally) belong to it; for rocks / flags only points standing above the local ground (the median
   height of a ring just outside the radius) are kept. Those points, splatted into the colour image, become
   - masks written straight into the label store (no SAM 2), or
   - SAM 2 prompts (a box around the depth mask plus a point at its most interior pixel) on the best frame(s).

Geometry: T_world_cam(t) = TF lookup at each frame's header stamp (mocap pose -> rover body via the URDF alias ->
camera optical frame). camera_info describes the raw image; for 180-degree clips projected pixels are rotated
(`prompts.rotate_uv_180`) and depth masks are rotated before they are stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import bag as bagio
from .clip import Clip
from .depth import DepthSource
from .landmarks import Landmark
from .prompts import Prompt, SeedObject, rotate_uv_180
from .store import encode
from .tf import (TfGraph, apply_T, find_tf_bags, guess_marker_link, inv_T, load_bag_tf, load_urdf, make_T, rpy_to_mat,
                 urdf_links, world_children)

CLASS_FOR_KIND = {"rock": "rock", "crater": "crater", "flag": "flag", "other": "unknown"}
SOURCE_BACKPROJ, SOURCE_DEPTH = "landmark_backproj", "landmark_depth"


# ---------------- TF + camera ----------------
@dataclass
class TfConfig:
    rover_bag: Path | None = None       # None = best-overlapping bag with /tf next to the clip's bag
    urdf: Path | None = None            # None = /robot_description from the bag, if recorded
    world: str = "world"
    mocap_body: str | None = None       # None = the (first) frame moving relative to `world`
    marker_link: str | None = None      # URDF link the mocap body is; None = a link named like *mocap* / *optitrack*
    camera_frame: str | None = None     # None = the clip's header frame_id
    # The physical camera is rolled 180 deg about its optical axis relative to the TF camera frame (TF / URDF
    # doesn't model the upside-down mount). None = assume so for 180-degree-rotated clips.
    camera_flipped: bool | None = None
    # Constant rotation Δ (roll, pitch, yaw in degrees, URDF convention) from the designed base frame (mocap pose
    # through the URDF) to the true one: R_world_base = R_world_base_designed · Δ. See imu_calib.py.
    base_correction_rpy_deg: list | None = None
    base_frame: str = "base_link"
    # extra identity edges "a=b" (e.g. realsense_front_link=realsense_link: URDF mount link = driver's camera root)
    aliases: list = field(default_factory=list)
    # rig calibration (python -m rigcalib): None = <rover bag dir>/rig_calib.json if present. It supplies Δ, the
    # camera mount correction, the camera clock offset, aliases and the marker link for every field left at None.
    rig_calib: Path | None = None
    use_rig_calib: bool = True


def build_tf(clip: Clip, cfg: TfConfig) -> tuple[TfGraph, dict]:
    fr = clip.frames
    lt0, lt1 = fr[0]["log_time_ns"], fr[-1]["log_time_ns"]
    info: dict = {"notes": []}
    rover = Path(cfg.rover_bag) if cfg.rover_bag else None
    if rover is None:
        ranked = find_tf_bags(Path(clip.meta["bag"]), lt0, lt1)
        if not ranked:
            raise LookupError(f"no bag with /tf or a pose topic overlaps this clip next to {clip.meta['bag']}")
        rover = ranked[0][0]
        if ranked[0][1] < 0.99:
            info["notes"].append(f"rover bag covers only {ranked[0][1]:.0%} of the clip")
    g = TfGraph()
    res = load_bag_tf(g, rover, (lt0, lt1))
    info["rover_bag"] = str(rover)
    cal = None
    if cfg.use_rig_calib:
        from rigcalib import RigCalib, find_calib
        cp = Path(cfg.rig_calib) if cfg.rig_calib else find_calib(rover)
        if cp is not None:
            cal = RigCalib.load(cp)
            info["rig_calib_path"] = str(cp)
            info["notes"].append(cal.summary())
    info["rig_calib"] = cal
    info["counts"] = res["counts"]
    clip_bag = Path(clip.meta["bag"])
    if clip_bag != rover:
        try:  # camera-side static frames recorded with the images, if any
            load_bag_tf(g, clip_bag, (lt0, lt1))
        except Exception:
            pass
    links: list[str] = []
    if cfg.urdf:
        f, m = load_urdf(g, cfg.urdf, "urdf")
        links = urdf_links(cfg.urdf)
        info["urdf"] = f"{cfg.urdf} ({f} fixed, {m} moving joints at zero)"
    elif res["robot_description"]:
        f, m = load_urdf(g, res["robot_description"], "urdf")
        links = urdf_links(res["robot_description"])
        info["urdf"] = f"/robot_description from the bag ({f} fixed, {m} moving joints at zero)"
    else:
        info["urdf"] = "none (bag TF only)"
    cam = cfg.camera_frame or fr[0]["frame_id"]
    info["camera_frame"] = cam
    extra = list(cfg.aliases or []) + [a for a in (cal.aliases if cal else []) if a not in (cfg.aliases or [])]
    for a in extra:
        if "=" not in a:
            raise ValueError(f"alias {a!r} is not of the form frame_a=frame_b")
        x, y = (t.strip() for t in a.split("=", 1))
        g.add_alias(x, y)
    info["extra_aliases"] = [a.replace("=", " ≡ ") for a in extra]
    bodies = world_children(g, cfg.world)
    body = cfg.mocap_body or (cal.mocap_body if cal and cal.mocap_body else None) or (bodies[0] if bodies else None)
    marker = cfg.marker_link or (cal.marker_link if cal and cal.marker_link else None) \
        or guess_marker_link(links or sorted(g.frames))
    info["mocap_bodies"], info["marker_candidates"] = bodies, [l for l in (links or sorted(g.frames))]
    info["alias"] = None
    if body and marker and body != marker and g.path(body, cam) is None:
        g.add_alias(body, marker)
        info["alias"] = f"{body} ≡ {marker}"
    corr = cfg.base_correction_rpy_deg
    if corr is None and cal is not None:
        corr = cal.base_correction_rpy_deg
    info["base_correction_rpy_deg"] = corr
    if corr is not None and any(abs(float(v)) > 0 for v in corr):
        if not info["alias"]:
            raise LookupError("a base correction needs the mocap body ≡ marker link alias (set both)")
        # alias edge A with T_world_body · A · T_marker_base = T_world_body · T_marker_base · Δ
        T_mb, _ = g.lookup(marker, cfg.base_frame, [fr[0]["stamp_ns"]])
        D = make_T(rpy_to_mat(*np.radians([float(v) for v in corr])), np.zeros(3))
        g.add_static(body, marker, T_mb[0] @ D @ inv_T(T_mb[0]), "alias")
        info["alias"] += f" · {cfg.base_frame} corrected by rpy ({', '.join(f'{float(v):+.2f}' for v in corr)}) deg"
    info["path"] = g.describe_path(cfg.world, cam)
    info["ok"] = g.path(cfg.world, cam) is not None
    if not info["ok"]:
        info["components"] = [sorted(c) for c in g.components()]
    return g, info


def color_camera_info(clip: Clip) -> dict:
    ci = clip.meta.get("camera_info")
    if ci:
        return ci
    topic = clip.meta["topic"].rsplit("/image", 1)[0] + "/camera_info"
    ci = bagio.read_camera_info(Path(clip.meta["bag"]), topic)
    if not ci:
        raise LookupError(f"clip has no camera_info and {topic} isn't in the bag")
    return ci


FLIP_Z180 = np.diag([-1.0, -1.0, 1.0, 1.0])  # 180 deg about the optical (z) axis


class ClipGeometry:
    """Per-frame pose of the *raw* camera (the one camera_info / depth describe) in the world, and projection into
    the clip's (possibly rotated) frames.

    `cam_corr` (4x4): T_world_rawcam = T_world_camframe · cam_corr (rig calibration's camera mount correction;
    `flipped` = the legacy 180 deg roll). `time_offset_ns`: camera header stamp + offset = TF (mocap) time."""

    def __init__(self, clip: Clip, g: TfGraph, world: str, cam_frame: str, camera_info: dict, flipped: bool = False,
                 cam_corr: np.ndarray | None = None, time_offset_ns: int = 0):
        self.clip, self.g, self.world, self.cam_frame, self.flipped = clip, g, world, cam_frame, flipped
        self.C = np.asarray(cam_corr, float) if cam_corr is not None else (FLIP_Z180 if flipped else np.eye(4))
        self.time_offset_ns = int(time_offset_ns)
        self.stamps = np.array([f["stamp_ns"] for f in clip.frames], np.int64)
        T, self.valid = g.lookup(world, cam_frame, self.stamps + self.time_offset_ns)
        self.T_wc = T @ self.C   # T_world_rawcam per frame
        self.T_cw = inv_T(self.T_wc)
        self.info = camera_info
        self.K = np.asarray(camera_info["K"], float).reshape(3, 3)
        self.D = np.asarray(camera_info.get("D") or [], float)
        self.hw = tuple(clip.size_hw)
        self.rot180 = clip.rotation_deg == 180

    def __len__(self):
        return len(self.stamps)

    def cam_positions(self) -> np.ndarray:
        return self.T_wc[:, :3, 3]

    def project(self, pts_w: np.ndarray, frames=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World points (M, 3) -> clip pixel coords (F, M, 2), camera z (F, M), in-image mask (F, M)."""
        frames = np.arange(len(self)) if frames is None else np.atleast_1d(frames)
        pts_w = np.asarray(pts_w, float).reshape(-1, 3)
        h, w = self.hw
        uv = np.full((len(frames), len(pts_w), 2), np.nan)
        zs = np.full((len(frames), len(pts_w)), np.nan)
        inside = np.zeros((len(frames), len(pts_w)), bool)
        # generous gate on the normalised coords so distortion can't fold far-off points back into the image
        gx, gy = 1.5 * max(self.K[0, 2], w - self.K[0, 2]) / self.K[0, 0], 1.5 * max(self.K[1, 2], h - self.K[1, 2]) / self.K[1, 1]
        for i, f in enumerate(frames):
            if not self.valid[f]:
                continue
            pc = apply_T(self.T_cw[f], pts_w)
            zs[i] = pc[:, 2]
            ok = (pc[:, 2] > 0.05)
            ok &= (np.abs(pc[:, 0]) < gx * np.maximum(pc[:, 2], 1e-6)) & (np.abs(pc[:, 1]) < gy * np.maximum(pc[:, 2], 1e-6))
            if not ok.any():
                continue
            p, _ = cv2.projectPoints(pc[ok], np.zeros(3), np.zeros(3), self.K, self.D if self.D.size else None)
            p = p.reshape(-1, 2)
            if self.rot180:
                p = rotate_uv_180(p, self.hw)
            uv[i, ok] = p
            inside[i, ok] = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        return uv, zs, inside


def build_geometry(clip: Clip, cfg: TfConfig) -> tuple[ClipGeometry, dict]:
    g, info = build_tf(clip, cfg)
    if not info["ok"]:
        raise LookupError(info["path"] + ". Connected groups: " +
                          " | ".join(", ".join(c) for c in info.get("components", [])))
    geom = ClipGeometry(clip, g, cfg.world, info["camera_frame"], color_camera_info(clip), *camera_model(clip, cfg, info))
    info["valid_frames"] = int(geom.valid.sum())
    return geom, info


def camera_model(clip: Clip, cfg: TfConfig, info: dict) -> tuple[bool, np.ndarray | None, int]:
    """(flipped, cam_corr, time_offset_ns) for ClipGeometry. An explicit cfg.camera_flipped wins; otherwise the rig
    calibration's measured mount correction and clock offset; otherwise the legacy guess (flipped for 180° clips)."""
    cal = info.get("rig_calib")
    off = 0
    if cal is not None:
        if cal.camera_frame and cal.camera_frame != info["camera_frame"]:
            info["notes"].append(f"rig calib is for {cal.camera_frame}, not {info['camera_frame']}: mount/clock not applied")
            cal = None
        else:
            off = cal.offset_ns("camera_color")
    info["camera_time_offset_ms"] = off / 1e6
    if cfg.camera_flipped is not None:
        info["flipped"], info["camera_model"] = cfg.camera_flipped, "manual"
        return cfg.camera_flipped, None, off
    if cal is not None:
        C = cal.camera_correction()
        info["flipped"] = cal.camera_correction_deg > 90
        info["camera_model"] = f"rig calib ({cal.camera_correction_deg:.1f} deg vs TF)"
        return info["flipped"], C, off
    flipped = clip.rotation_deg == 180
    info["flipped"], info["camera_model"] = flipped, "guess (180° clip)" if flipped else "guess"
    return flipped, None, 0


def shape_samples(lm: Landmark, r: float) -> np.ndarray:
    """Points outlining a landmark: a disc for craters, a sphere for everything else. Row 0 is the centre."""
    c = np.asarray(lm.xyz, float)
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 1)
    if lm.kind == "crater":
        return np.vstack([c, c + r * ring])
    pts = [c, c + r * ring]
    for zf in (-0.7, 0.7):
        pts.append(c + r * np.c_[0.71 * ring[:, :2], np.full(len(a), zf)])
    pts.append(c + [[0, 0, r], [0, 0, -r]])
    return np.vstack(pts)


@dataclass
class LandmarkView:
    """One landmark over every clip frame."""
    lm: Landmark
    radius: float
    uv: np.ndarray        # (F, 2) centre
    z: np.ndarray         # (F,) camera z of the centre
    rng: np.ndarray       # (F,) camera -> centre distance
    box: np.ndarray       # (F, 4) clipped bbox of the visible outline samples (nan when none)
    any_in: np.ndarray    # (F,) some part of the outline is in the image
    centre_in: np.ndarray # (F,) the centre is in the image with a margin


def landmark_views(geom: ClipGeometry, landmarks: list[Landmark], radius_of: Callable[[Landmark], float],
                   margin: float = 0.04, frames=None) -> list[LandmarkView]:
    frames = np.arange(len(geom)) if frames is None else np.atleast_1d(frames)
    h, w = geom.hw
    mx, my = margin * w, margin * h
    cam = geom.cam_positions()[frames]
    out = []
    for lm in landmarks:
        r = radius_of(lm)
        S = shape_samples(lm, r)
        uv, z, inside = geom.project(S, frames)
        rng = np.linalg.norm(cam - np.asarray(lm.xyz), axis=1)
        rng[~geom.valid[frames]] = np.inf
        front = (z > 0.05) & np.isfinite(uv[..., 0])
        bx = np.full((len(frames), 4), np.nan)
        anyf = front.any(1)
        if anyf.any():
            u = np.where(front, uv[..., 0], np.nan)[anyf]
            v = np.where(front, uv[..., 1], np.nan)[anyf]
            bx[anyf] = np.stack([np.clip(np.nanmin(u, 1), 0, w - 1), np.clip(np.nanmin(v, 1), 0, h - 1),
                                 np.clip(np.nanmax(u, 1), 0, w - 1), np.clip(np.nanmax(v, 1), 0, h - 1)], 1)
        c = uv[:, 0]
        cin = inside[:, 0] & (c[:, 0] >= mx) & (c[:, 0] < w - mx) & (c[:, 1] >= my) & (c[:, 1] < h - my)
        out.append(LandmarkView(lm, r, c, z[:, 0], rng, bx, inside.any(1), cin))
    return out


# ---------------- seeding ----------------
@dataclass
class SeedParams:
    kinds: tuple = ("rock", "crater")
    max_range: float = 6.0            # m from the camera
    min_range: float = 0.4
    keyframes: int = 1                # prompted frames per object (spread over its visible frames)
    prompt: str = "point+box"         # backprojection: point / box / point+box
    occlusion_check: bool = True      # backprojection: skip keyframes where depth says the landmark is hidden
    depth_stride: int = 2
    min_height: float = 0.02          # depth: rock / flag points must be this far above the local ground (m)
    ground_ring: float = 0.3          # depth: width of the ring outside the radius used for the ground height (m)
    min_points: int = 40              # depth: fewer points than this on a frame = no mask there
    min_area: int = 60                # depth: drop mask blobs smaller than this (px)


@dataclass
class SeedReport:
    seeded: list[str] = field(default_factory=list)
    skipped: dict = field(default_factory=dict)       # name -> reason

    def text(self) -> str:
        s = f"{len(self.seeded)} seeded"
        if self.skipped:
            s += f", {len(self.skipped)} skipped (" + "; ".join(f"{k}: {v}" for k, v in self.skipped.items()) + ")"
        return s


def _chunks_best(frames: np.ndarray, score: np.ndarray, k: int) -> list[int]:
    """Split `frames` (sorted) into k contiguous chunks; the lowest-score frame of each."""
    if not len(frames):
        return []
    return [int(c[np.argmin(score[c])]) for c in np.array_split(frames, min(k, len(frames))) if len(c)]


def _visible_range(v: LandmarkView, p: SeedParams) -> tuple[int, int] | None:
    vis = np.nonzero(v.any_in & (v.rng <= p.max_range))[0]
    return (int(vis[0]), int(vis[-1])) if len(vis) else None


def seed_backprojection(geom: ClipGeometry, landmarks: list[Landmark], radius_of, p: SeedParams,
                        depth: DepthSource | None = None, progress=None) -> tuple[list[SeedObject], SeedReport]:
    rep = SeedReport()
    lms = [l for l in landmarks if l.include and l.kind in p.kinds]
    views = landmark_views(geom, lms, radius_of)
    plans = []   # (view, frame range, candidate keyframes per chunk)
    for v in views:
        fr = _visible_range(v, p)
        if fr is None:
            rep.skipped[v.lm.name] = "never in view within range"
            continue
        near = (v.z > p.min_range) & (v.rng <= p.max_range)
        elig = np.nonzero(v.centre_in & near)[0]
        if not len(elig):  # only ever near the image edge: accept the centre anywhere in the image
            elig = np.nonzero(near & np.isfinite(v.uv[:, 0]) & (v.uv[:, 0] >= 0) & (v.uv[:, 0] < geom.hw[1])
                              & (v.uv[:, 1] >= 0) & (v.uv[:, 1] < geom.hw[0]))[0]
        if not len(elig):
            rep.skipped[v.lm.name] = "only partly in view (centre always outside the image)"
            continue
        chunks = [c[np.argsort(v.rng[c])][:4] for c in np.array_split(elig, min(p.keyframes, len(elig))) if len(c)]
        plans.append((v, fr, chunks))
    occluded: set[tuple[str, int]] = set()
    if p.occlusion_check and depth is not None and plans:
        queries: dict[int, list[tuple[str, np.ndarray, float]]] = {}
        for v, _, chunks in plans:
            for c in chunks:
                for f in c:
                    raw = rotate_uv_180(v.uv[f], geom.hw)[0] if geom.rot180 else v.uv[f]
                    queries.setdefault(int(f), []).append((v.lm.name, raw, float(v.z[f])))
        near = depth.nearest(sorted(queries))
        by_idx: dict[int, list[int]] = {}
        for f, k in near.items():
            by_idx.setdefault(k, []).append(f)
        for n, (k, _, d) in enumerate(depth.read(sorted(by_idx))):
            al = depth.align(d, p.depth_stride)
            for f in by_idx[k]:
                for name, (u, vv), z in queries[f]:
                    u, vv = int(round(u)), int(round(vv))
                    win = al.zbuf[max(0, vv - 4):vv + 5, max(0, u - 4):u + 5]
                    win = win[np.isfinite(win)]
                    if len(win) and np.median(win) < z - (0.15 + 0.05 * z):
                        occluded.add((name, f))
            if progress:
                progress(0.9 * (n + 1) / max(len(by_idx), 1))
    seeds = []
    for v, fr, chunks in plans:
        keys = []
        for c in chunks:
            ok = [int(f) for f in c if (v.lm.name, int(f)) not in occluded]
            if ok:
                keys.append(ok[0])
        if not keys:
            rep.skipped[v.lm.name] = "occluded on every candidate frame"
            continue
        prompts = []
        for f in keys:
            x0, y0, x1, y1 = v.box[f]
            if "box" in p.prompt and np.isfinite(x0) and (x1 - x0) >= 3 and (y1 - y0) >= 3:
                prompts.append(Prompt(f, 0, "box", [float(x0), float(y0), float(x1), float(y1)], source=SOURCE_BACKPROJ))
            if "point" in p.prompt or not prompts:
                prompts.append(Prompt(f, 0, "point", [float(v.uv[f, 0]), float(v.uv[f, 1])], source=SOURCE_BACKPROJ))
        seeds.append(SeedObject(CLASS_FOR_KIND.get(v.lm.kind, "unknown"), prompts, tag=v.lm.name,
                                meta={"landmark": v.lm.name, "method": SOURCE_BACKPROJ,
                                      "in_view": [int(min(fr[0], *keys)), int(max(fr[1], *keys))]}))
        rep.seeded.append(v.lm.name)
    return seeds, rep


@dataclass
class FrameMask:
    rle: dict
    area: int
    bbox: tuple            # x0, y0, x1, y1 in clip coords
    interior: tuple        # most interior pixel (x, y) in clip coords
    touches_border: bool


def _mask_from_uv(uv: np.ndarray, hw: tuple[int, int], stride: int, min_area: int,
                  single: bool = False) -> np.ndarray | None:
    """Splat points into a mask, close the gaps between them, fill holes. `single`: open away thin ground
    tails and keep only the largest blob (one rock / flag per landmark)."""
    h, w = hw
    m = np.zeros((h, w), np.uint8)
    ui = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
    vi = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
    m[vi, ui] = 1
    k = 2 * stride + 1
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(stride, 1) * 2 - 1,) * 2))
    if single:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    if single and n > 1:
        keep[1:] &= stats[1:, cv2.CC_STAT_AREA] == stats[1:, cv2.CC_STAT_AREA].max()
    m = keep[lab].astype(np.uint8)
    if not m.any():
        return None
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(m, cs, -1, 1, -1)  # fill holes (glints / dropouts inside the object)
    return m.astype(bool)


def depth_masks_for_frame(geom: ClipGeometry, depth: DepthSource, d: np.ndarray, f: int, views: list[LandmarkView],
                          p: SeedParams, depth_stamp: int | None = None) -> dict[str, np.ndarray]:
    """{landmark name: bool mask in clip coords} for clip frame f from raw depth `d` (metres) captured at
    `depth_stamp` (header stamp; None = the colour frame's). Depth points go to the world with the camera pose at
    the depth's own capture time."""
    al = depth.align(d, p.depth_stride)
    if not len(al.pts):
        return {}
    T = geom.T_wc[f]
    if depth_stamp is not None and abs(int(depth_stamp) - int(geom.stamps[f])) > 1_000_000:
        Td, ok = geom.g.lookup(geom.world, geom.cam_frame, [int(depth_stamp) + geom.time_offset_ns])
        if ok[0]:
            T = Td[0] @ geom.C
    pw = apply_T(T, al.pts)
    out = {}
    for v in views:
        if not (v.any_in[f] and v.rng[f] <= p.max_range):
            continue
        c = np.asarray(v.lm.xyz)
        reach = v.radius + p.ground_ring
        near = (np.abs(pw[:, 0] - c[0]) <= reach) & (np.abs(pw[:, 1] - c[1]) <= reach)
        if near.sum() < p.min_points:
            continue
        q, uv = pw[near], al.uv[near]
        dxy = np.hypot(q[:, 0] - c[0], q[:, 1] - c[1])
        sel = dxy <= v.radius
        if v.lm.kind != "crater":
            ring = (dxy > v.radius) & (dxy <= reach)
            if ring.sum() >= 20:
                sel &= q[:, 2] > np.median(q[ring, 2]) + p.min_height
        thin = v.lm.kind == "flag"  # a pole + small flag: few points, small blob
        if sel.sum() < (max(p.min_points // 5, 5) if thin else p.min_points):
            continue
        m = _mask_from_uv(uv[sel], depth.color_hw, p.depth_stride, p.min_area // 4 if thin else p.min_area,
                          single=v.lm.kind != "crater")
        if m is None:
            continue
        if geom.rot180:
            m = m[::-1, ::-1]
        out[v.lm.name] = np.ascontiguousarray(m)
    return out


def _frame_mask(m: np.ndarray) -> FrameMask:
    ys, xs = np.nonzero(m)
    dt = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    iy, ix = np.unravel_index(int(np.argmax(dt)), dt.shape)
    h, w = m.shape
    return FrameMask(encode(m), int(m.sum()), (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                     (int(ix), int(iy)), bool(xs.min() == 0 or ys.min() == 0 or xs.max() == w - 1 or ys.max() == h - 1))


def seed_depth(geom: ClipGeometry, landmarks: list[Landmark], radius_of, p: SeedParams, depth: DepthSource,
               output: str = "masks", progress=None, cancel=lambda: False) -> tuple[list[SeedObject], SeedReport]:
    """output = "masks" (store them directly) or "prompts" (box + interior point on the best keyframes)."""
    rep = SeedReport()
    lms = [l for l in landmarks if l.include and l.kind in p.kinds]
    views = landmark_views(geom, lms, radius_of)
    frames = sorted({int(f) for v in views for f in np.nonzero(v.any_in & (v.rng <= p.max_range))[0]})
    near = depth.nearest(frames)
    by_idx: dict[int, list[int]] = {}
    for f, k in near.items():
        by_idx.setdefault(k, []).append(f)
    masks: dict[str, dict[int, FrameMask]] = {v.lm.name: {} for v in views}
    for n, (k, stamp, d) in enumerate(depth.read(sorted(by_idx))):
        if cancel():
            break
        for f in by_idx[k]:
            for name, m in depth_masks_for_frame(geom, depth, d, f, views, p, stamp).items():
                masks[name][f] = _frame_mask(m)
        if progress:
            progress((n + 1) / max(len(by_idx), 1))
    seeds = []
    for v in views:
        fm = masks[v.lm.name]
        if not fm:
            rep.skipped[v.lm.name] = ("never in view within range" if _visible_range(v, p) is None
                                      else "no depth points on it")
            continue
        fs = np.array(sorted(fm))
        if output == "masks":
            seeds.append(SeedObject(CLASS_FOR_KIND.get(v.lm.kind, "unknown"), [], tag=v.lm.name,
                                    meta={"landmark": v.lm.name, "method": SOURCE_DEPTH},
                                    masks={int(f): fm[f].rle for f in fs}))
        else:
            # best keyframes: big masks that don't touch the image border
            score = np.zeros(len(geom))
            for f in fs:
                score[f] = -fm[f].area * (0.25 if fm[f].touches_border else 1.0)
            prompts = []
            for f in _chunks_best(fs, score, p.keyframes):
                x0, y0, x1, y1 = fm[f].bbox
                prompts.append(Prompt(f, 0, "box", [float(x0), float(y0), float(x1), float(y1)], source=SOURCE_DEPTH))
                prompts.append(Prompt(f, 0, "point", [float(fm[f].interior[0]), float(fm[f].interior[1])],
                                      source=SOURCE_DEPTH))
            seeds.append(SeedObject(CLASS_FOR_KIND.get(v.lm.kind, "unknown"), prompts, tag=v.lm.name,
                                    meta={"landmark": v.lm.name, "method": SOURCE_DEPTH}))
        rep.seeded.append(v.lm.name)
    return seeds, rep
