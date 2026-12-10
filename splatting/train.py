"""Stages 3 and 4: `train` (geometry + colour) and `train-features` (per-Gaussian latent, geometry frozen).

Both run chunk by chunk (partition.py), so peak VRAM is set by the largest chunk, not the scene.

Geometry (per chunk): RGB L1 + SSIM and a relative depth L1 against the aligned depth, all restricted to the pixels
whose depth lands in the chunk; gsplat's DefaultStrategy densifies / prunes, with a hard cap on the Gaussian count
derived from the VRAM budget. Sparse views make depth supervision the main regulariser.

Features (per chunk, per feature set): only `feat` is optimised (L1 to the PCA latent of each pixel's mask) on the
keyframes that have masks. Geometry is shared, so new extractors / pooling choices only rerun this cheap stage.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import remove

from .model import bytes_per_gaussian, init_params, load_chunk, render, render_options, save_chunk, ssim
from .partition import Partition, build_partition, chunk_pixel_mask

MODEL_DIR = "model"


@dataclass
class TrainConfig:
    iters: int = 7000
    sh_degree: int = 1                # sparse views: keep view dependence low
    sh_every: int = 1000              # raise the active SH degree every n steps
    lambda_ssim: float = 0.2
    lambda_depth: float = 0.5         # relative depth L1 weight
    lambda_scale: float = 0.01        # penalty on Gaussians larger than max_scale
    max_scale: float = 0.25           # m
    init_opacity: float = 0.3
    refine_frac: float = 0.6          # densify / prune during the first refine_frac of the steps
    grow_grad2d: float = 0.0002
    vram_gb: float = 7.0              # budget for one chunk; caps the Gaussian count
    max_gaussians: int = 3_000_000    # hard cap per chunk (min with the VRAM-derived cap)
    # partition
    max_seeds: int = 600_000
    min_chunk: float = 1.0
    halo: float = 0.5
    min_view_frac: float = 0.02
    repartition: bool = False
    # learning rates (gsplat simple_trainer defaults; means scaled by the chunk size)
    lr_means: float = 1.6e-4
    lr_scales: float = 5e-3
    lr_quats: float = 1e-3
    lr_opacities: float = 5e-2
    lr_sh0: float = 2.5e-3
    lr_shN: float = 2.5e-3 / 20
    log_every: int = 500
    metric_every: int = 25            # steps between metric records (metrics.jsonl / other sinks)
    seed: int = 0


def _nometric(event: str = "step", **kv):
    pass


def _gpu_cap(cfg: TrainConfig, latent: int = 0) -> int:
    # half of the budget for parameters + optimiser state, the rest for rasterisation buffers / images
    cap = int(cfg.vram_gb * 0.5 * 2 ** 30 / bytes_per_gaussian(cfg.sh_degree, latent))
    return min(cap, cfg.max_gaussians)


def _load_views(scene, chunk, part: Partition, views: list[int], device: str):
    """Images, depth and the chunk pixel masks of `views`, pinned on the CPU."""
    data = {}
    K = scene.K
    for v in views:
        d = scene.depth(v)
        m = chunk_pixel_mask(scene.mask_depth(v), K, scene.T_wc(v), chunk, part.halo / 2)
        data[v] = (torch.from_numpy(scene.image(v)).pin_memory(), torch.from_numpy(d).pin_memory(),
                   torch.from_numpy(m).pin_memory())
    return data


def _viewmat(scene, v: int, device: str) -> torch.Tensor:
    return torch.from_numpy(np.linalg.inv(scene.T_wc(v))).float().to(device)[None]


def get_partition(scene, cfg: TrainConfig, log=print) -> Partition:
    p = scene.root / "partition.json"
    if p.is_file() and not cfg.repartition:
        return Partition.load(scene.root)
    log("partitioning seeds:")
    part = build_partition(scene, cfg.max_seeds, cfg.min_chunk, cfg.halo, cfg.min_view_frac, log)
    part.save(scene.root)
    return part


def train_geometry(scene, cfg: TrainConfig, chunks: list[int] | None = None, device: str = "cuda", log=print,
                   metric=_nometric):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    part = get_partition(scene, cfg, log)
    seeds = scene.seeds()
    out = scene.root / MODEL_DIR
    out.mkdir(exist_ok=True)
    (out / "train_config.json").write_text(json.dumps(asdict(cfg), indent=1))
    cap = _gpu_cap(cfg)
    log(f"{len(part.chunks)} chunk(s); cap {cap:,} Gaussians per chunk for {cfg.vram_gb} GB")
    K = torch.from_numpy(scene.K).float().to(device)[None]
    W, H = scene.size_wh
    todo = [c for c in part.chunks if chunks is None or c.id in chunks]
    for ci, c in enumerate(todo):
        t0 = time.time()
        sel = c.contains(seeds["xyz"], part.halo)
        if not sel.any() or not c.views:
            log(f"chunk {c.id}: no seeds or views, skipped")
            continue
        sub = {k: v[sel] for k, v in seeds.items()}
        if len(sub["xyz"]) > cap:
            keep = rng.choice(len(sub["xyz"]), cap, replace=False)
            sub = {k: v[keep] for k, v in sub.items()}
        params = init_params(sub, cfg.sh_degree, cfg.init_opacity, device=device)
        lo, hi = c.grown(part.halo)
        scene_scale = float(max(1.0, 0.5 * np.linalg.norm(hi - lo)))
        lrs = {"means": cfg.lr_means * scene_scale, "scales": cfg.lr_scales, "quats": cfg.lr_quats,
               "opacities": cfg.lr_opacities, "sh0": cfg.lr_sh0, "shN": cfg.lr_shN}
        opt = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
        sched = torch.optim.lr_scheduler.ExponentialLR(opt["means"], gamma=0.01 ** (1.0 / cfg.iters))
        strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=int(cfg.iters * cfg.refine_frac),
                                   refine_every=100, reset_every=10 ** 9, grow_grad2d=cfg.grow_grad2d)
        strategy.check_sanity(params, opt)
        state = strategy.initialize_state(scene_scale=scene_scale)
        data = _load_views(scene, c, part, c.views, device)
        vmats = {v: _viewmat(scene, v, device) for v in c.views}
        log(f"chunk {c.id} ({ci + 1}/{len(todo)}): {len(params['means']):,} seeds -> Gaussians, {len(c.views)} views, "
            f"scale {scene_scale:.2f} m")
        metric("chunk_start", chunk=c.id, index=ci, of=len(todo), n=len(params["means"]), views=len(c.views))
        psnr_v = float("nan")
        torch.cuda.reset_peak_memory_stats()
        order = []
        for step in range(cfg.iters):
            if not order:
                order = list(rng.permutation(c.views))
            v = order.pop()
            img, dep, msk = (t.to(device, non_blocking=True) for t in data[v])
            gt = img.float() / 255.0
            sh = min(step // cfg.sh_every, cfg.sh_degree)
            r = render(params, vmats[v], K, W, H, sh, with_rgb=True, with_depth=True)
            strategy.step_pre_backward(params, opt, state, step, r["info"])
            m = msk.float()[..., None]
            npx = m.sum().clamp_min(1.0)
            pred = r["rgb"][0]
            l1 = ((pred - gt).abs() * m).sum() / (npx * 3)
            s = ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])[0].permute(1, 2, 0)
            lssim = 1 - (s * m).sum() / (npx * 3)
            dv = (dep > 0) & msk
            ld = ((r["depth"][0, ..., 0][dv] - dep[dv]).abs() / dep[dv]).mean() if dv.any() else pred.sum() * 0
            big = torch.relu(torch.exp(params["scales"]).amax(-1) - cfg.max_scale)
            loss = (1 - cfg.lambda_ssim) * l1 + cfg.lambda_ssim * lssim + cfg.lambda_depth * ld + cfg.lambda_scale * big.mean()
            loss.backward()
            for o in opt.values():
                o.step()
                o.zero_grad(set_to_none=True)
            sched.step()
            strategy.step_post_backward(params, opt, state, step, r["info"], packed=True)
            n = len(params["means"])
            if n > cap:
                op = torch.sigmoid(params["opacities"]).detach()
                drop = torch.zeros(n, dtype=torch.bool, device=device)
                drop[torch.argsort(op)[: n - cap]] = True
                remove(params, opt, state, drop)
            last = step + 1 == cfg.iters
            do_log, do_metric = (step + 1) % cfg.log_every == 0 or last, (step + 1) % cfg.metric_every == 0 or last
            if do_log or do_metric:
                with torch.no_grad():
                    mse = (((pred - gt) ** 2) * m).sum() / (npx * 3)
                    psnr_v = float(-10 * torch.log10(mse.clamp_min(1e-10)))
                rec = {"loss": loss.item(), "l1": l1.item(), "ssim": 1 - lssim.item(), "depth": ld.item(),
                       "psnr": psnr_v, "n": len(params["means"]), "it_s": (step + 1) / (time.time() - t0),
                       "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30, "lr_means": sched.get_last_lr()[0],
                       "sh": sh, "view": int(v)}
                if do_metric:
                    metric("step", chunk=c.id, step=step + 1, iters=cfg.iters, **rec)
                if do_log:
                    log(f"  [{c.id}] {step + 1:>6}/{cfg.iters}  loss {rec['loss']:.4f}  psnr {psnr_v:5.2f}  "
                        f"depth {rec['depth']:.3f}  N {rec['n']:,}  {rec['it_s']:.1f} it/s  peak {rec['peak_gb']:.2f} GB")
        with torch.no_grad():
            core = torch.from_numpy(c.contains(params["means"].cpu().numpy())).bool()
        save_chunk(out / f"chunk_{c.id:03d}.pt", params, core,
                   {"chunk": c.id, "sh_degree": cfg.sh_degree, "lo": c.lo, "hi": c.hi,
                    "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30, "seconds": time.time() - t0})
        log(f"chunk {c.id}: {int(core.sum()):,} core / {len(core):,} Gaussians saved in {time.time() - t0:.0f}s")
        metric("chunk_end", chunk=c.id, n=len(core), core=int(core.sum()), psnr=psnr_v,
               seconds=round(time.time() - t0, 1))
        del params, opt, state, data
        torch.cuda.empty_cache()


@dataclass
class FeatureTrainConfig:
    iters: int = 3000
    lr: float = 5e-3
    log_every: int = 500
    metric_every: int = 25
    seed: int = 0


def train_features(scene, feature: str, cfg: FeatureTrainConfig, chunks: list[int] | None = None,
                   device: str = "cuda", log=print, metric=_nometric):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    fdir = scene.root / "features" / feature
    dense = json.loads((fdir / "meta.json").read_text()).get("pool") == "dense"
    ropts = render_options(scene, device)
    latent = torch.from_numpy(np.load(fdir / "latent.npy")).float().to(device)
    d = latent.shape[1]
    latent = torch.cat([torch.zeros(1, d, device=device), latent])     # row 0 = "no segment"
    part = Partition.load(scene.root)
    out = scene.root / MODEL_DIR / "features" / feature
    out.mkdir(parents=True, exist_ok=True)
    K = torch.from_numpy(scene.K).float().to(device)[None]
    W, H = scene.size_wh
    # dense feature sets: one (gh, gw, d) latent map per view, fitted on every pixel the chunk owns;
    # mask feature sets: one latent per segment, fitted on the segment's pixels
    have = {int(p.stem) for p in (fdir / ("dense" if dense else "targets")).glob("*.npy" if dense else "*.png")}
    todo = [c for c in part.chunks if chunks is None or c.id in chunks]
    for ci, c in enumerate(todo):
        t_chunk = time.time()
        path = scene.root / MODEL_DIR / f"chunk_{c.id:03d}.pt"
        if not path.is_file():
            continue
        views = [v for v in c.views if v in have]
        geo, core, extra = load_chunk(path, device)
        n = len(geo["means"])
        feat = torch.nn.Parameter(torch.zeros(n, d, device=device))
        opt = torch.optim.Adam([feat], lr=cfg.lr, eps=1e-15)
        seen = torch.zeros(n, dtype=torch.bool, device=device)
        metric("chunk_start", chunk=c.id, index=ci, of=len(todo), n=n, views=len(views))
        if not views:
            log(f"chunk {c.id}: no keyframes with masks, latent left at 0")
        else:
            t0 = time.time()
            tg = {}
            for v in views:
                m = chunk_pixel_mask(scene.mask_depth(v), scene.K, scene.T_wc(v), c, part.halo / 2)
                if dense:
                    z = torch.from_numpy(np.load(fdir / "dense" / f"{v:06d}.npy")).permute(2, 0, 1)   # (d, gh, gw)
                    tg[v] = (z.pin_memory(), torch.from_numpy(m).pin_memory())
                    continue
                t = cv2.imread(str(fdir / "targets" / f"{v:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.int64)
                t[~m] = 0
                tg[v] = torch.from_numpy(t).pin_memory()
            vmats = {v: _viewmat(scene, v, device) for v in views}
            order = []
            for step in range(cfg.iters):
                if not order:
                    order = list(rng.permutation(views))
                v = order.pop()
                if dense:
                    z, sup = (x.to(device, non_blocking=True) for x in tg[v])
                    if not sup.any():
                        continue
                    target = torch.nn.functional.interpolate(z[None].float(), size=(H, W), mode="bilinear",
                                                             align_corners=False)[0].permute(1, 2, 0)
                    r = render(geo, vmats[v], K, W, H, 0, feat=feat, with_rgb=False, with_depth=False, **ropts)
                    loss = (r["feat"][0][sup] - target[sup]).abs().mean()
                else:
                    t = tg[v].to(device, non_blocking=True)
                    sup = t > 0
                    if not sup.any():
                        continue
                    r = render(geo, vmats[v], K, W, H, 0, feat=feat, with_rgb=False, with_depth=False, **ropts)
                    loss = (r["feat"][0][sup] - latent[t[sup]]).abs().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                seen |= feat.grad.abs().sum(-1) > 0
                opt.step()
                if (step + 1) % cfg.metric_every == 0 or step + 1 == cfg.iters:
                    metric("step", chunk=c.id, step=step + 1, iters=cfg.iters, loss=loss.item(), n=n,
                           supervised=int(seen.sum()), it_s=(step + 1) / (time.time() - t0))
                if (step + 1) % cfg.log_every == 0 or step + 1 == cfg.iters:
                    log(f"  [{c.id}] {step + 1:>6}/{cfg.iters}  latent L1 {loss.item():.4f}  "
                        f"supervised {int(seen.sum()):,}/{n:,}  {(step + 1) / (time.time() - t0):.1f} it/s")
        torch.save({"feat": feat.detach().cpu().half(), "seen": seen.cpu(), "feature": feature, "chunk": c.id},
                   out / f"chunk_{c.id:03d}.pt")
        metric("chunk_end", chunk=c.id, n=n, seconds=round(time.time() - t_chunk, 1))
        del geo, feat, opt
        torch.cuda.empty_cache()
    log(f"features '{feature}' -> {out}")
