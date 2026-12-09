"""Poses + sparse geometry for RGB-only clips (GoPro / any video) with COLMAP (pycolmap), and their alignment to the
survey's metric `world` frame.

    frames ──SIFT──► sequential matches ──mapper──► cameras (one shared camera), poses, 3D points
                                              (global = GLOMAP's mapper when pycolmap >= 4 has it, else incremental)

Alignment (`align`): labeled objects (COCO tracks of the label clip) are triangulated from their mask centroids in
the SfM frame and matched to survey landmarks:
    tags   track tag == landmark name (set tags in the labeler), >= 3 matches
    auto   tags if they give >= 3 matches, else a search over triples of tracks x triples of same-kind landmarks,
           keeping the similarity with the most inliers (needs >= 3 inliers, reports the residuals)
    none   keep the SfM frame, normalised so the median camera-to-point depth is 2 units (units: "sfm")
"""

from __future__ import annotations

import ctypes
import itertools
import os
import site
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

GLOBAL_DEPTH_NORM = 2.0     # unaligned scenes: median camera-to-point depth after normalisation


def import_pycolmap():
    """pycolmap; the CUDA 12 build needs its pip CUDA runtime preloaded (the loader doesn't search there, and the
    venv's torch brings CUDA 13 under different sonames)."""
    os.environ.setdefault("GLOG_minloglevel", "1")      # COLMAP's per-image INFO lines -> off (warnings stay)
    try:
        import pycolmap
        return pycolmap
    except (ImportError, RuntimeError):
        pass
    for sp in site.getsitepackages():
        for lib in ("nvidia/cuda_runtime/lib/libcudart.so.12", "nvidia/curand/lib/libcurand.so.10"):
            p = os.path.join(sp, lib)
            if os.path.isfile(p):
                ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
    import pycolmap
    return pycolmap


@dataclass
class SfmResult:
    T_wc: dict[str, np.ndarray]     # image name -> 4x4 world <- camera (OpenCV), SfM frame
    camera: dict                    # {"model", "width", "height", "params"} (COLMAP convention)
    xyz: np.ndarray                 # (P, 3) points
    rgb: np.ndarray                 # (P, 3) uint8
    track_len: np.ndarray           # (P,)
    err: np.ndarray                 # (P,) mean reprojection error (px)
    obs: dict[str, tuple[np.ndarray, np.ndarray]]   # image name -> (uv (k, 2), point index (k,)) observations
    stats: dict


def run_sfm(image_dir: Path, names: list[str], work: Path, camera_model: str = "OPENCV", mapper: str = "auto",
            overlap: int = 10, max_image_size: int = 1920, max_features: int = 8192, log=print) -> SfmResult:
    """COLMAP on `names` (files in image_dir, in temporal order) -> the largest reconstruction."""
    pc = import_pycolmap()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    db = work / "database.db"
    if db.exists():
        db.unlink()
    t0 = time.time()
    dev = pc.Device.auto
    ex = pc.FeatureExtractionOptions()
    ex.max_image_size = max_image_size
    ex.sift.max_num_features = max_features
    reader = pc.ImageReaderOptions()
    reader.camera_model = camera_model
    log(f"sfm: SIFT on {len(names)} frames ({camera_model}, one shared camera, cuda {pc.has_cuda}) ...")
    pc.extract_features(str(db), str(image_dir), image_names=names, camera_mode=pc.CameraMode.SINGLE,
                        camera_model=camera_model, reader_options=reader, extraction_options=ex, device=dev)
    t1 = time.time()
    pairing = pc.SequentialPairingOptions()
    pairing.overlap = overlap
    pairing.quadratic_overlap = True
    log(f"sfm: sequential matching (overlap {overlap}, quadratic) ... [extraction {t1 - t0:.0f}s]")
    pc.match_sequential(str(db), pairing_options=pairing, device=dev)
    t2 = time.time()
    out = work / "sparse"
    out.mkdir(exist_ok=True)
    use_global = mapper == "global" or (mapper == "auto" and hasattr(pc, "global_mapping"))
    if mapper == "global" and not hasattr(pc, "global_mapping"):
        raise RuntimeError(f"pycolmap {pc.__version__} has no global mapper (needs pycolmap >= 4); use --sfm-mapper incremental")
    log(f"sfm: {'global' if use_global else 'incremental'} mapping ... [matching {t2 - t1:.0f}s]")
    if use_global:
        recs = pc.global_mapping(str(db), str(image_dir), str(out))
    else:
        opts = pc.IncrementalPipelineOptions()
        opts.multiple_models = True
        # global BA after every 40% growth instead of 10%: the incremental mapper's cost on long sequential clips
        # is dominated by repeated global bundle adjustment (local BA still runs after every image)
        opts.ba_global_frames_ratio = 1.4
        opts.ba_global_points_ratio = 1.4
        opts.ba_global_max_num_iterations = 30
        recs = pc.incremental_mapping(str(db), str(image_dir), str(out), options=opts)
    t3 = time.time()
    if not recs:
        raise RuntimeError("COLMAP reconstructed nothing (too little overlap / texture?)")
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    rec.write(str(out))
    log(f"sfm: {rec.num_reg_images()}/{len(names)} frames registered in the largest of {len(recs)} model(s), "
        f"{rec.num_points3D():,} points, reprojection {rec.compute_mean_reprojection_error():.2f} px "
        f"[mapping {t3 - t2:.0f}s]")
    return _result(rec, {"frames": len(names), "registered": rec.num_reg_images(), "models": len(recs),
                         "points": rec.num_points3D(), "reproj_px": rec.compute_mean_reprojection_error(),
                         "mapper": "global" if use_global else "incremental", "pycolmap": pc.__version__,
                         "seconds": {"extract": t1 - t0, "match": t2 - t1, "map": t3 - t2}})


def _result(rec, stats: dict) -> SfmResult:
    cams = list(rec.cameras.values())
    cam = cams[0]
    ids = list(rec.point3D_ids())
    pidx = {pid: i for i, pid in enumerate(ids)}
    pts = [rec.point3D(pid) for pid in ids]
    xyz = np.array([p.xyz for p in pts], float).reshape(-1, 3)
    rgb = np.array([p.color for p in pts], np.uint8).reshape(-1, 3)
    tl = np.array([p.track.length() for p in pts], int)
    err = np.array([p.error for p in pts], float)
    T_wc, obs = {}, {}
    for iid in rec.reg_image_ids():
        im = rec.image(iid)
        M = np.eye(4)
        M[:3] = im.cam_from_world().matrix() if callable(im.cam_from_world) else im.cam_from_world.matrix()
        T_wc[im.name] = np.linalg.inv(M)
        uv, pi = [], []
        for p2 in im.points2D:
            if p2.has_point3D():
                uv.append(p2.xy)
                pi.append(pidx[p2.point3D_id])
        obs[im.name] = (np.asarray(uv, float).reshape(-1, 2), np.asarray(pi, int))
    camera = {"model": cam.model.name, "width": int(cam.width), "height": int(cam.height),
              "params": [float(x) for x in cam.params]}
    stats["camera"] = camera
    return SfmResult(T_wc, camera, xyz, rgb, tl, err, obs, stats)


# ---------------- camera model -> undistortion ----------------
def colmap_undistort_maps(camera: dict, scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple]:
    """(K, K_new, map1, map2, size_wh) undistorting a COLMAP camera to a pinhole at `scale`."""
    m, p = camera["model"], np.asarray(camera["params"], float)
    w, h = camera["width"], camera["height"]
    ws, hs = int(round(w * scale)), int(round(h * scale))
    S = np.diag([ws / w, hs / h, 1.0])
    if m in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        f, cx, cy = p[:3]
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        D = np.array([p[3] if len(p) > 3 else 0.0, p[4] if m == "RADIAL" else 0.0, 0, 0])
    elif m in ("PINHOLE", "OPENCV", "FULL_OPENCV"):
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]])
        D = p[4:] if len(p) > 4 else np.zeros(4)
    elif m == "OPENCV_FISHEYE":
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]])
        D = p[4:8]
        Kn = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (w, h), np.eye(3), balance=0.0)
        K_new = S @ Kn
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K_new, (ws, hs), cv2.CV_32FC1)
        return K, K_new, m1, m2, (ws, hs)
    else:
        raise ValueError(f"unsupported COLMAP camera model {m}")
    Kn, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0.0, (w, h)) if np.any(D) else (K.copy(), None)
    K_new = S @ Kn
    m1, m2 = cv2.initUndistortRectifyMap(K, D, None, K_new, (ws, hs), cv2.CV_32FC1)
    return K, K_new, m1, m2, (ws, hs)


def colmap_undistort_points(camera: dict, uv: np.ndarray) -> np.ndarray:
    """Distorted pixels (N, 2) -> normalised camera coords (N, 2)."""
    m, p = camera["model"], np.asarray(camera["params"], float)
    uv = np.asarray(uv, float).reshape(-1, 1, 2)
    if m == "OPENCV_FISHEYE":
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]])
        return cv2.fisheye.undistortPoints(uv, K, p[4:8]).reshape(-1, 2)
    K, _, _, _, _ = colmap_undistort_maps(camera, 1.0)
    D = np.asarray(p[4:] if m in ("OPENCV", "FULL_OPENCV") else
                   [p[3] if len(p) > 3 else 0.0, p[4] if m == "RADIAL" else 0.0, 0, 0], float)
    return cv2.undistortPoints(uv, K, D if np.any(D) else None).reshape(-1, 2)


# ---------------- similarity alignment ----------------
def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """s, R, t with dst ≈ s R src + t (least squares, proper rotation)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, d])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean())
    return s, R, md - s * R @ ms


def triangulate_rays(origins: np.ndarray, dirs: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares point closest to rays (origin, unit dir); returns (point, max angle between rays in deg)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in zip(origins, dirs):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    c = np.clip(dirs @ dirs.T, -1, 1)
    return x, float(np.degrees(np.arccos(c.min())))


@dataclass
class Alignment:
    method: str
    s: float
    R: np.ndarray
    t: np.ndarray
    matches: list            # [(track label, landmark name, residual m)]
    rms_m: float

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self.s * x @ self.R.T + self.t

    def apply_T(self, T_wc: np.ndarray) -> np.ndarray:
        out = T_wc.copy()
        out[:3, :3] = self.R @ T_wc[:3, :3]
        out[:3, 3] = self.apply(T_wc[:3, 3])
        return out


def align_tracks(tracks: dict[str, dict], landmarks: list[dict], method: str = "auto", inlier_m: float = 0.25,
                 log=print) -> Alignment | None:
    """tracks: {label: {"xyz", "kind", "tag"}} in the SfM frame; landmarks: survey dicts (name, kind, xyz)."""
    lms = [l for l in landmarks if l.get("include", True)]
    by_name = {l["name"]: l for l in lms}
    pairs = [(k, by_name[t["tag"]]["name"]) for k, t in tracks.items() if t.get("tag") in by_name]
    if len(pairs) >= 3 and method in ("auto", "tags"):
        src = np.array([tracks[k]["xyz"] for k, _ in pairs])
        dst = np.array([by_name[n]["xyz"] for _, n in pairs], float)
        s, R, t = umeyama(src, dst)
        res = np.linalg.norm(s * src @ R.T + t - dst, axis=1)
        return Alignment("tags", s, R, t, [(k, n, float(r)) for (k, n), r in zip(pairs, res)],
                         float(np.sqrt(np.mean(res ** 2))))
    if method == "tags":
        log(f"align: only {len(pairs)} tagged tracks match survey landmarks (need 3)")
        return None
    keys = list(tracks)
    if len(keys) < 3 or len(lms) < 3:
        return None
    X = np.array([tracks[k]["xyz"] for k in keys])
    Y = np.array([l["xyz"] for l in lms], float)
    kind_t = [tracks[k]["kind"] for k in keys]
    kind_l = [l["kind"] for l in lms]
    best = None
    for tri in itertools.combinations(range(len(keys)), 3):
        a = X[list(tri)]
        if np.linalg.norm(np.cross(a[1] - a[0], a[2] - a[0])) < 1e-9:
            continue
        for ltri in itertools.permutations(range(len(lms)), 3):
            if any(kind_t[i] != kind_l[j] for i, j in zip(tri, ltri)):
                continue
            s, R, t = umeyama(a, Y[list(ltri)])
            if not (0.01 < s < 100) or np.linalg.norm(s * a @ R.T + t - Y[list(ltri)], axis=1).max() > inlier_m:
                continue
            Z = s * X @ R.T + t
            d = np.linalg.norm(Z[:, None] - Y[None], axis=2)
            d[np.array(kind_t)[:, None] != np.array(kind_l)[None]] = np.inf
            # one-to-one greedy assignment
            used_l, match = set(), []
            for i, j in sorted(((i, int(np.argmin(d[i]))) for i in range(len(keys))), key=lambda ij: d[ij]):
                if d[i, j] < inlier_m and j not in used_l:
                    used_l.add(j)
                    match.append((i, j))
            score = (len(match), -sum(d[i, j] for i, j in match))
            if best is None or score > best[0]:
                best = (score, match)
    if best is None or len(best[1]) < 3:
        log("align: no consistent set of >= 3 tracks <-> survey landmarks")
        return None
    match = best[1]
    src, dst = X[[i for i, _ in match]], Y[[j for _, j in match]]
    s, R, t = umeyama(src, dst)
    res = np.linalg.norm(s * src @ R.T + t - dst, axis=1)
    return Alignment("auto", s, R, t, [(keys[i], lms[j]["name"], float(r)) for (i, j), r in zip(match, res)],
                     float(np.sqrt(np.mean(res ** 2))))
