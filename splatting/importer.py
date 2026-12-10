"""`import-splat`: a scene dir from a splat trained elsewhere (3DGS / SparseGS PLY + the COLMAP model of its training
views), so the feature stages, `render` and `view` work on it. The Gaussians are copied unchanged (one chunk, every
Gaussian in its core); nothing here optimises or edits them.

    python -m splatting import-splat gopro_sparsegs_plain_world.ply data/splats/gopro_sparsegs \\
        --colmap colmap_world/gopro/sparse/0 --images colmap_world/gopro/images \\
        --clip data/labels/GOPRO__scan/video/000000-052160_s250_w1920 \\
        --train-transform transforms/gopro_to_world.json --sh-fix inverse-rotation --rasterizer classic

Writes the usual layout: scene.json (camera, views, bounds, "holdout", "render" options), images/ at --scale,
cover/ (the splat's own expected depth, mm, used for per-chunk pixel masks), partition.json (one chunk) and
model/chunk_000.pt. A render-vs-image PSNR check is logged (train / held-out).

Render options stored in scene.json "render" and honoured by every renderer here (`model.render_options`):
    rasterize_mode / eps2d  classic 3DGS (SparseGS: 0.3 px dilation) or mip-splatting's antialiased 2D filter
    near                    the 3DGS rasteriser culls Gaussians nearer than 0.2 training units; floaters just in front
                            of the training cameras were never pruned, so the cull is kept (0.2 s with --train-transform)
    sh_dir_rotation         --sh-fix inverse-rotation: the aligned_semantic_splats export rotated the SH coefficients
                            by R^T instead of R; colours are evaluated at directions R^T R^T d instead (no edit to the SH)
Principal point: the image centre, as 3DGS trains (COLMAP's cx, cy are ignored).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import render, render_options, save_chunk
from .partition import Chunk, Partition
from .scene import SCENE_JSON, Scene, View


def read_ply(path: Path) -> tuple[dict[str, torch.Tensor], int]:
    from plyfile import PlyData
    v = PlyData.read(str(path))["vertex"].data
    names = v.dtype.names
    if "filter_3D" in names:
        raise ValueError(f"{path} is a mip-splatting PLY (filter_3D): its 3D filter is not supported by this renderer yet")
    f = lambda *k: np.stack([np.asarray(v[x], np.float32) for x in k], 1)  # noqa: E731
    rest = sorted((n for n in names if n.startswith("f_rest_")), key=lambda n: int(n.split("_")[-1]))
    k = len(rest) // 3 + 1
    deg = int(round(np.sqrt(k))) - 1
    assert (deg + 1) ** 2 == k, f"{len(rest)} f_rest_* columns is not an SH degree"
    n = len(v)
    p = {"means": f("x", "y", "z"),
         "scales": f("scale_0", "scale_1", "scale_2"),                    # log, as stored
         "quats": f("rot_0", "rot_1", "rot_2", "rot_3"),                  # w x y z, as stored (gsplat normalises)
         "opacities": np.asarray(v["opacity"], np.float32),               # logit, as stored
         "sh0": f("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :],
         "shN": f(*rest).reshape(n, 3, k - 1).transpose(0, 2, 1) if rest else np.zeros((n, 0, 3), np.float32)}
    return {a: torch.from_numpy(np.ascontiguousarray(b)) for a, b in p.items()}, deg


def import_splat(ply: Path, out: Path, colmap: Path, images: Path, clip: Path, scale: float = 0.5,
                 train_transform: Path | None = None, sh_fix: str = "none", rasterizer: str = "classic",
                 kernel_size: float = 0.1, holdout: int = 8, semantic: Path | None = None, device: str = "cuda",
                 log=print) -> Path:
    from .sfm import import_pycolmap
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "cover").mkdir(exist_ok=True)
    rec = import_pycolmap().Reconstruction(str(colmap))
    cams = list(rec.cameras.values())
    assert len(cams) == 1, f"expected one shared camera, got {len(cams)}"
    cam = cams[0]
    assert cam.model.name in ("PINHOLE", "SIMPLE_PINHOLE"), f"COLMAP camera is {cam.model.name}: undistort first"
    W, H = round(cam.width * scale), round(cam.height * scale)
    Kc = cam.calibration_matrix()
    K = np.array([[Kc[0, 0] * W / cam.width, 0, W / 2], [0, Kc[1, 1] * H / cam.height, H / 2], [0, 0, 1]])
    ims = sorted(rec.images.values(), key=lambda im: im.name)
    tt = json.loads(Path(train_transform).read_text()) if train_transform else None
    ropt = {"rasterize_mode": rasterizer, "eps2d": 0.3 if rasterizer == "classic" else kernel_size,
            "near": 0.2 * (float(tt["s"]) if tt else 1.0)}
    if sh_fix == "inverse-rotation":
        if tt is None:
            raise ValueError("--sh-fix inverse-rotation needs --train-transform")
        R = np.asarray(tt["R"], float)
        ropt["sh_dir_rotation"] = (R @ R).tolist()
    views, hold = [], []
    for i, im in enumerate(ims):
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        T_cw = np.eye(4)
        T_cw[:3] = cfw.matrix()
        stem = Path(im.name).stem
        ann = False
        if semantic is not None and (Path(semantic) / f"{stem}.png").is_file():
            s = cv2.imread(str(Path(semantic) / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
            ann = bool(((s > 0) & (s < 3)).any())
        views.append(View(idx=i, clip_idx=int(stem) if stem.isdigit() else i, stamp_ns=0, T_wc=np.linalg.inv(T_cw).tolist(),
                          has_depth=False, annotated=ann))
        if holdout and i % holdout == 0:
            hold.append(i)
        img = cv2.imread(str(Path(images) / im.name), cv2.IMREAD_COLOR)
        assert img is not None, f"missing {Path(images) / im.name}"
        cv2.imwrite(str(out / "images" / f"{i:06d}.jpg"), cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    params, deg = read_ply(Path(ply))
    n = len(params["means"])
    lo = (params["means"].min(0).values - 1.0).tolist()
    hi = (params["means"].max(0).values + 1.0).tolist()
    centres = np.array([v.T_wc for v in views])[:, :3, 3]
    meta = {"source": "import-splat", "ply": str(Path(ply).resolve()), "colmap": str(Path(colmap).resolve()),
            "clip": str(Path(clip).resolve()), "camera": {"K": K.tolist(), "size_wh": [W, H], "scale": scale,
                                                          "colmap_size_wh": [cam.width, cam.height]},
            "views": [v.__dict__ for v in views], "holdout": hold, "render": ropt,
            "bounds": {"lo": np.percentile(centres, 0, 0).tolist(), "hi": np.percentile(centres, 100, 0).tolist(),
                       "gaussians_lo": lo, "gaussians_hi": hi},
            "train_transform": str(Path(train_transform).resolve()) if train_transform else None, "sh_fix": sh_fix,
            "n_gaussians": n, "sh_degree": deg}
    (out / SCENE_JSON).write_text(json.dumps(meta, indent=1))
    train_views = [v.idx for v in views if v.idx not in set(hold)]
    Partition([Chunk(0, lo, hi, n, train_views, [1.0] * len(train_views))], halo=0.0, max_seeds=n, min_size=0.0).save(out)
    save_chunk(out / "model" / "chunk_000.pt", params, torch.ones(n, dtype=torch.bool),
               {"sh_degree": deg, "imported_from": str(Path(ply).resolve())})
    log(f"{n:,} Gaussians (SH degree {deg}) from {ply}; {len(views)} views at {W}x{H}, {len(hold)} held out; "
        f"render options {ropt if 'sh_dir_rotation' not in ropt else {**ropt, 'sh_dir_rotation': 'R^T R^T'}}")

    # the splat's own depth (cover/) for per-chunk pixel masks, and a PSNR check of the import
    scene = Scene.open(out)
    g = {k: v.to(device) for k, v in params.items()}
    opts = render_options(scene, device)
    Kt = torch.from_numpy(K).float().to(device)[None]
    psnr = {"train": [], "test": []}
    with torch.no_grad():
        for v in views:
            vm = torch.from_numpy(np.linalg.inv(np.asarray(v.T_wc))).float().to(device)[None]
            r = render(g, vm, Kt, W, H, deg, packed=False, **opts)
            a = r["alpha"][0, ..., 0]
            d = torch.where(a > 0.5, r["depth"][0, ..., 0], torch.zeros_like(a))
            cv2.imwrite(str(out / "cover" / f"{v.idx:06d}.png"), (d.clamp(0, 65.0) * 1000).cpu().numpy().astype(np.uint16))
            rgb = (r["rgb"][0].clamp(0, 1) * 255 + 0.5).byte().cpu().numpy().astype(np.float32)
            gt = scene.image(v.idx).astype(np.float32)
            psnr["test" if v.idx in hold else "train"].append(-10 * np.log10(np.mean((rgb - gt) ** 2) / 255 ** 2))
    msg = ", ".join(f"{k} {np.mean(x):.2f} dB ({len(x)} views)" for k, x in psnr.items() if x)
    meta["import_psnr"] = {k: float(np.mean(x)) for k, x in psnr.items() if x}
    (out / SCENE_JSON).write_text(json.dumps(meta, indent=1))
    log(f"render vs image PSNR: {msg} -> {out}")
    return out
