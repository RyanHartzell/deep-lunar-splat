"""`prepare` for RGB-only input (`--source sfm`, the default for video clips): COLMAP poses + sparse points.

    dense clip (e.g. GoPro every 25th frame) ──run_sfm──► poses, one shared camera, 3D points
    label clip (e.g. every 250th frame, annotations.json) ──► keyframes (matched by video frame index)
                                                         └──► triangulated objects ──► survey alignment

Writes the same scene layout as the ROS path, with:
    depth/000000.png   sparse depth of the 3D points the view observed (track >= sfm_min_track, low error):
                       supervision only where COLMAP triangulated something
    cover/000000.png   a coarse dense fill of that, only for assigning pixels / views to chunks
    sfm/               COLMAP database + sparse model (cameras / images / points3D .bin)
    seeds.npz          the 3D points; footprint = mean distance to the 3 nearest points
Units: metres in the survey `world` when the alignment succeeds, otherwise the SfM frame normalised so the median
camera-to-point depth is 2 ("sfm" units: nothing metric about it).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from labeler.clip import Clip, read_session
from labeler.costmap import workspace_polygon
from labeler.landmarks import load_survey

from .geometry import grow_polygon, point_in_polygon
from .scene import SCENE_JSON, PrepareConfig, Scene, View, _views_wanted, frame_key
from .sfm import (GLOBAL_DEPTH_NORM, align_tracks, colmap_undistort_maps, colmap_undistort_points, run_sfm,
                  triangulate_rays)


def _annotated(label: Clip, keymap: dict) -> tuple[dict[int, list[dict]], int]:
    """{scene clip idx: [annotations]} for the label clip's annotations, and how many labeled frames had no match."""
    p = label.root / "annotations.json"
    if not p.is_file():
        return {}, 0
    ann = json.loads(p.read_text())
    by, missing = {}, set()
    for a in ann["annotations"]:
        k = keymap.get(frame_key(label, a["image_id"]))
        if k is None:
            missing.add(a["image_id"])
            continue
        by.setdefault(k, []).append(a)
    return by, len(missing)


def _label_tracks(label: Clip, ann_by_view: dict[int, list[dict]], names: list[str], sfm, log) -> dict[str, dict]:
    """Labeled objects triangulated in the SfM frame from their bbox centres: {label: {xyz, kind, tag, n}}."""
    ann = json.loads((label.root / "annotations.json").read_text())
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    rays: dict[str, dict] = {}
    for f, lst in ann_by_view.items():
        T = sfm.T_wc.get(names[f])
        if T is None:
            continue
        uv = np.array([[a["bbox"][0] + a["bbox"][2] / 2, a["bbox"][1] + a["bbox"][3] / 2] for a in lst])
        n = colmap_undistort_points(sfm.camera, uv)
        d = np.column_stack([n, np.ones(len(n))]) @ T[:3, :3].T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        for a, di in zip(lst, d):
            key = f"{cats.get(a['category_id'], '?')}#{a.get('track_id') if a.get('track_id') is not None else a['id']}"
            r = rays.setdefault(key, {"o": [], "d": [], "kind": cats.get(a["category_id"], "?"), "tag": a.get("tag", "")})
            r["o"].append(T[:3, 3])
            r["d"].append(di)
    out = {}
    for k, r in rays.items():
        if len(r["o"]) < 3:
            continue
        x, ang = triangulate_rays(np.array(r["o"]), np.array(r["d"]))
        if ang < 5.0:
            continue
        out[k] = {"xyz": x, "kind": r["kind"], "tag": r["tag"], "n": len(r["o"]), "angle_deg": ang}
    log(f"labels: {len(out)} of {len(rays)} tracks triangulated (>= 3 views, >= 5 deg baseline)")
    return out


def _cover(depth: np.ndarray, cell: int = 8) -> np.ndarray:
    """Dense, coarse depth from sparse samples: median per cell, holes filled with the nearest cell's value."""
    from scipy import ndimage

    H, W = depth.shape
    h, w = (H + cell - 1) // cell, (W + cell - 1) // cell
    pad = np.zeros((h * cell, w * cell), np.float32)
    pad[:H, :W] = depth
    blocks = pad.reshape(h, cell, w, cell).transpose(0, 2, 1, 3).reshape(h, w, -1)
    blocks = np.where(blocks > 0, blocks, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(blocks, axis=2)
    have = np.isfinite(med)
    if not have.any():
        return np.zeros_like(depth)
    _, (iy, ix) = ndimage.distance_transform_edt(~have, return_indices=True)
    filled = med[iy, ix]
    return cv2.resize(filled, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.float32)


def prepare_sfm(cfg: PrepareConfig, log=print) -> Scene:
    t_start = time.time()
    clip = Clip.open(cfg.clip)
    if clip.rotation_deg == 180:
        raise NotImplementedError("sfm on 180-degree-rotated clips: extract the clip without rotation")
    label = Clip.open(cfg.labels) if cfg.labels else clip
    sess = read_session(label.root) or read_session(clip.root)
    survey = cfg.survey or (Path(sess["survey"]) if sess.get("survey") else None)
    out = Path(cfg.out)
    for d in ("images", "depth", "cover"):
        (out / d).mkdir(parents=True, exist_ok=True)

    # ---- keyframes: label clip frames -> scene clip frames by source index ----
    keymap = {frame_key(clip, i): i for i in range(len(clip))}
    ann_by_view, missing = _annotated(label, keymap)
    if label.root != clip.root:
        log(f"labels: {label.root.name}: {len(ann_by_view)} labeled frames matched in {clip.root.name}"
            + (f", {missing} without a matching frame (pick a dense stride that divides the label stride)" if missing else ""))
    annotated = set(ann_by_view)

    # ---- COLMAP on every clip frame ----
    names = [clip.frame_path(i).name for i in range(len(clip))]
    sfm = run_sfm(clip.root / "frames", names, out / "sfm", cfg.sfm_camera_model, cfg.sfm_mapper, cfg.sfm_overlap,
                  cfg.sfm_max_image_size, log=log)
    good = (sfm.track_len >= cfg.sfm_min_track) & (sfm.err <= cfg.sfm_max_error)
    log(f"sfm: {good.sum():,}/{len(good):,} points with track >= {cfg.sfm_min_track} and error <= {cfg.sfm_max_error} px")

    # ---- survey + alignment to world ----
    landmarks, workspace = [], np.zeros((0, 2))
    if survey:
        lms = load_survey(survey)
        landmarks = [l.to_dict() for l in lms]
        workspace = workspace_polygon(lms)
        log(f"survey: {len(lms)} landmarks from {survey}")
    align, align_info = None, {"method": "none"}
    if landmarks and cfg.align != "none" and ann_by_view:
        tracks = _label_tracks(label, ann_by_view, names, sfm, log)
        align = align_tracks(tracks, landmarks, cfg.align, log=log)
        if align is not None:
            align_info = {"method": align.method, "scale": align.s, "R": align.R.tolist(), "t": align.t.tolist(),
                          "rms_m": align.rms_m, "matches": align.matches}
            log(f"align ({align.method}): {len(align.matches)} objects -> survey, RMS {align.rms_m * 100:.1f} cm, "
                f"scale {align.s:.4f} m/unit: " + ", ".join(f"{a}={b} ({r * 100:.0f} cm)" for a, b, r in align.matches))
    if align is not None:
        T_wc = {n: align.apply_T(T) for n, T in sfm.T_wc.items()}
        xyz = align.apply(sfm.xyz)
        units, world = "m", "world"
    else:
        # normalise: median camera-to-point depth = GLOBAL_DEPTH_NORM
        zs = []
        for n, (uv, pi) in sfm.obs.items():
            T = np.linalg.inv(sfm.T_wc[n])
            p = sfm.xyz[pi[good[pi]]]
            zs.append((p @ T[:3, :3].T + T[:3, 3])[:, 2])
        s = GLOBAL_DEPTH_NORM / float(np.median(np.concatenate(zs))) if zs else 1.0
        T_wc = {}
        for n, T in sfm.T_wc.items():
            T = T.copy()
            T[:3, 3] *= s
            T_wc[n] = T
        xyz = sfm.xyz * s
        units, world = "sfm", "sfm"
        align_info.update(normalise_scale=s)
        log(f"no alignment to the survey: SfM frame, normalised (x{s:.4f}) so the median depth is {GLOBAL_DEPTH_NORM} units")

    # ---- views: undistorted images, sparse depth, cover depth ----
    reg = {i for i, n in enumerate(names) if n in T_wc}
    want = [f for f in _views_wanted(cfg, len(clip), annotated) if f in reg]
    if not want:
        raise ValueError("no clip frames registered by COLMAP")
    K, Kn, m1, m2, (W, H) = colmap_undistort_maps(sfm.camera, cfg.scale)
    views: dict[int, View] = {}
    for vi, f in enumerate(want):
        n = names[f]
        rgb = cv2.remap(clip.load_rgb(f), m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(str(out / "images" / f"{vi:06d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        uv, pi = sfm.obs[n]
        keep = good[pi]
        T_cw = np.linalg.inv(T_wc[n])
        pc = xyz[pi[keep]] @ T_cw[:3, :3].T + T_cw[:3, 3]
        nrm = colmap_undistort_points(sfm.camera, uv[keep])
        u = np.round(Kn[0, 0] * nrm[:, 0] + Kn[0, 2]).astype(int)
        v = np.round(Kn[1, 1] * nrm[:, 1] + Kn[1, 2]).astype(int)
        ok = (pc[:, 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        d = np.zeros((H, W), np.float32)
        order = np.argsort(-pc[ok, 2])                       # nearest written last
        d[v[ok][order], u[ok][order]] = pc[ok, 2][order]
        cv2.imwrite(str(out / "depth" / f"{vi:06d}.png"), np.round(d * 1000).clip(0, 65535).astype(np.uint16))
        cv2.imwrite(str(out / "cover" / f"{vi:06d}.png"), np.round(_cover(d) * 1000).clip(0, 65535).astype(np.uint16))
        views[f] = View(vi, f, int(clip.frames[f]["stamp_ns"]), T_wc[n].tolist(), bool(ok.sum() >= 10),
                        f in annotated, depth_px=int(ok.sum()))

    # ---- seeds ----
    from scipy.spatial import cKDTree
    P, C, tl = xyz[good], sfm.rgb[good], sfm.track_len[good]
    dist, _ = cKDTree(P).query(P, k=4)
    foot = np.clip(dist[:, 1:].mean(1), 1e-4, None).astype(np.float32)
    seeds = {"xyz": P.astype(np.float32), "rgb": C.astype(np.uint8), "footprint": foot,
             "n_points": np.ones(len(P), np.int32), "n_views": tl.astype(np.int32)}
    if cfg.crop_workspace is not None and len(workspace) >= 3 and align is not None:
        keep = point_in_polygon(seeds["xyz"][:, :2].astype(np.float64), grow_polygon(workspace, cfg.crop_workspace))
        log(f"workspace crop (pad {cfg.crop_workspace} m): kept {keep.sum():,}/{len(keep):,} seeds")
        seeds = {k: v[keep] for k, v in seeds.items()}
    np.savez_compressed(out / "seeds.npz", **seeds)
    lo, hi = np.percentile(seeds["xyz"], 0.5, 0), np.percentile(seeds["xyz"], 99.5, 0)

    meta = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": "sfm", "clip": str(clip.root.resolve()),
        "label_clip": str(label.root.resolve()) if label.root != clip.root else None,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "rover_bag": None, "survey": str(survey) if survey else None, "urdf": None, "tf": None,
        "depth": {"kind": "sfm_sparse", "min_track": cfg.sfm_min_track, "max_error_px": cfg.sfm_max_error},
        "sfm": sfm.stats, "alignment": align_info,
        "camera": {"K": Kn.tolist(), "size_wh": [W, H], "scale": cfg.scale, "colmap_camera": sfm.camera,
                   "raw_camera_info": None, "clip_rotation_deg": 0},
        "world_frame": world, "units": units,
        "bounds": {"lo": lo.tolist(), "hi": hi.tolist()},
        "n_seeds": int(len(seeds["xyz"])), "landmarks": landmarks if align is not None else [],
        "workspace": workspace.tolist() if align is not None else [],
        "views": [asdict(views[f]) for f in want],
    }
    (out / SCENE_JSON).write_text(json.dumps(meta, indent=1, default=float))
    log(f"scene: {len(want)} views ({sum(v.annotated for v in views.values())} keyframes with masks), "
        f"{len(seeds['xyz']):,} seeds, {W}x{H}, units {units}, in {time.time() - t_start:.0f}s -> {out}")
    return Scene.open(out)
