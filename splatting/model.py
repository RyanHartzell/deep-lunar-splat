"""Gaussians with an extra per-Gaussian latent feature, rendered with gsplat.

Parameters (torch.nn.ParameterDict, names gsplat's strategies expect):
    means (N, 3)  scales (N, 3, log)  quats (N, 4)  opacities (N, logit)  sh0 (N, 1, 3)  shN (N, K-1, 3)
    feat (N, d)   only in the feature stage; a separate file per feature set, so one geometry serves many models

One rasterisation call renders [RGB | latent | expected depth] together: colours are evaluated from the SH on the
torch side (gsplat.spherical_harmonics) and concatenated with the latent, so the D-channel kernel blends them in one
pass with identical weights.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from gsplat import rasterization, spherical_harmonics

C0 = 0.28209479177387814


def rgb_to_sh(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb - 0.5) / C0


def init_params(seeds: dict[str, np.ndarray], sh_degree: int, init_opacity: float = 0.3,
                scale_mult: float = 1.0, min_scale: float = 0.003, device: str = "cuda") -> torch.nn.ParameterDict:
    """Gaussians from depth seeds: centre = voxel mean, isotropic scale = the depth pixel footprint (which already
    grows with range), colour = mean RGB of the voxel."""
    xyz = torch.as_tensor(seeds["xyz"], dtype=torch.float32)
    n = len(xyz)
    rgb = torch.as_tensor(seeds["rgb"], dtype=torch.float32) / 255.0
    fp = torch.as_tensor(seeds["footprint"], dtype=torch.float32).clamp_min(min_scale) * scale_mult
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1.0
    K = (sh_degree + 1) ** 2
    shN = torch.zeros(n, K - 1, 3)
    p = {
        "means": xyz,
        "scales": torch.log(fp)[:, None].repeat(1, 3),
        "quats": quats,
        "opacities": torch.logit(torch.full((n,), init_opacity)),
        "sh0": rgb_to_sh(rgb)[:, None, :],
        "shN": shN,
    }
    return torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(device)) for k, v in p.items()})


def render(params, viewmats: torch.Tensor, Ks: torch.Tensor, width: int, height: int, sh_degree: int,
           feat: torch.Tensor | None = None, with_rgb: bool = True, with_depth: bool = True,
           camera_model: str = "pinhole", near: float = 0.05, far: float = 1e3, packed: bool = True,
           backgrounds: torch.Tensor | None = None, sh_dir_rotation: torch.Tensor | None = None,
           rasterize_mode: str = "classic", eps2d: float = 0.3):
    """Render C cameras. Returns dict(rgb (C,H,W,3)?, feat (C,H,W,d)?, depth (C,H,W,1)?, alpha (C,H,W,1), info).

    sh_dir_rotation (3, 3): evaluate the SH at view directions `dirs @ sh_dir_rotation` (row vectors), for imported
    splats whose SH coefficients sit in another frame than their means (see `render_options`)."""
    means = params["means"]
    parts, names = [], []
    if with_rgb:
        coeffs = torch.cat([params["sh0"], params["shN"]], 1)                       # (N, K, 3)
        if viewmats.shape[0] != 1:
            raise ValueError("RGB rendering evaluates view-dependent colour for one camera at a time")
        if sh_degree > 0:
            campos = torch.linalg.inv(viewmats[0])[:3, 3]
            dirs = means - campos
            if sh_dir_rotation is not None:
                dirs = dirs @ sh_dir_rotation
            rgb = spherical_harmonics(sh_degree, dirs, coeffs[:, :(sh_degree + 1) ** 2])
        else:
            rgb = coeffs[:, 0] * C0
        parts.append(torch.clamp_min(rgb + 0.5, 0.0))
        names.append(("rgb", 3))
    if feat is not None:
        parts.append(feat)
        names.append(("feat", feat.shape[-1]))
    if not parts:  # depth only
        parts.append(torch.zeros(len(means), 1, device=means.device))
        names.append(("_", 1))
    colors = torch.cat(parts, -1)
    out, alpha, info = rasterization(
        means, params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]), colors,
        viewmats, Ks, width, height, near_plane=near, far_plane=far, packed=packed, camera_model=camera_model,
        render_mode="RGB+ED" if with_depth else "RGB", backgrounds=backgrounds, rasterize_mode=rasterize_mode,
        eps2d=eps2d)
    res, c = {"alpha": alpha, "info": info}, 0
    for name, d in names:
        res[name] = out[..., c:c + d]
        c += d
    if with_depth:
        res["depth"] = out[..., c:c + 1]
    res.pop("_", None)
    return res


def render_options(scene, device: str = "cuda") -> dict:
    """Extra `render` kwargs a scene asks for (scene.json "render"; empty for scenes trained here). Imported splats
    (`import-splat`) store the rasteriser they were trained with, their near-plane cull and any SH frame fix."""
    o = dict(scene.meta.get("render") or {})
    out = {}
    if "near" in o:
        out["near"] = float(o["near"])
    if "rasterize_mode" in o:
        out["rasterize_mode"] = o["rasterize_mode"]
    if "eps2d" in o:
        out["eps2d"] = float(o["eps2d"])
    if o.get("sh_dir_rotation") is not None:
        out["sh_dir_rotation"] = torch.tensor(o["sh_dir_rotation"], dtype=torch.float32, device=device)
    return out


def save_chunk(path: Path, params, core: torch.Tensor, extra: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"params": {k: v.detach().cpu() for k, v in params.items()}, "core": core.cpu(), **(extra or {})}, path)


def load_chunk(path: Path, device: str = "cpu", core_only: bool = False) -> tuple[dict, torch.Tensor, dict]:
    d = torch.load(path, map_location=device, weights_only=False)
    p, core = d.pop("params"), d.pop("core")
    if core_only:
        p = {k: v[core.to(v.device)] for k, v in p.items()}
    return p, core, d


def ssim(x: torch.Tensor, y: torch.Tensor, window: int = 11) -> torch.Tensor:
    """SSIM map (B, C, H, W) with a Gaussian window (no reduction, so it can be masked)."""
    sigma = 1.5
    g = torch.exp(-((torch.arange(window, device=x.device) - window // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).to(x.dtype)
    C = x.shape[1]
    k = (g[:, None] @ g[None, :])[None, None].repeat(C, 1, 1, 1)
    f = lambda t: torch.nn.functional.conv2d(t, k, padding=window // 2, groups=C)  # noqa: E731
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))


def bytes_per_gaussian(sh_degree: int, latent: int = 0, adam: bool = True) -> int:
    floats = 3 + 3 + 4 + 1 + 3 * (sh_degree + 1) ** 2 + latent
    return floats * 4 * (4 if adam else 1)   # param + grad + 2 Adam moments


def expected_lr_decay(step: int, total: int, final: float = 0.01) -> float:
    return final ** (min(step, total) / max(total, 1))

