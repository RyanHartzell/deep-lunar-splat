"""Stage 5: render the chunked splat (RGB, depth, latent features, text relevancy) from the scene's cameras, and
a top-down orthographic BEV aligned cell-for-cell with the labeler's nav2 costmap.

Chunks stay on the CPU; for each camera only the chunks whose core box meets the frustum are gathered and sent to
the GPU (nearest first, up to `max_gpu_gaussians`), so rendering a large scene never needs it all in VRAM.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .features import CANONICAL_NEGATIVES, Codec, Extractor
from .model import load_chunk, render, render_options
from .partition import Partition, frustum_visible
from .train import MODEL_DIR


class SplatModel:
    def __init__(self, scene, feature: str | None = None, max_gpu_gaussians: int = 4_000_000, device: str = "cuda"):
        self.scene, self.device, self.budget = scene, device, max_gpu_gaussians
        self.part = Partition.load(scene.root)
        self.chunks: dict[int, dict] = {}
        self.sh_degree = 0
        fdir = scene.root / MODEL_DIR / "features" / feature if feature else None
        for c in self.part.chunks:
            p = scene.root / MODEL_DIR / f"chunk_{c.id:03d}.pt"
            if not p.is_file():
                continue
            params, core, extra = load_chunk(p)
            self.sh_degree = max(self.sh_degree, int(extra.get("sh_degree", 0)))
            if fdir is not None and (fdir / p.name).is_file():
                fd = torch.load(fdir / p.name, weights_only=False)
                params["feat"] = fd["feat"].float()
                params["seen"] = fd["seen"]
            self.chunks[c.id] = {k: v[core] for k, v in params.items()}
        if not self.chunks:
            raise FileNotFoundError(f"no trained chunks in {scene.root / MODEL_DIR}")
        self.codec = Codec(scene.root / "features" / feature) if feature else None
        self.feature = feature
        self.ropts = render_options(scene, device)
        self._gpu_key, self._gpu = None, None

    def __len__(self):
        return sum(len(c["means"]) for c in self.chunks.values())

    def gather(self, T_cw: np.ndarray | None, K: np.ndarray, size_wh, ortho: bool = False) -> dict:
        """Gaussians of the visible chunks on the GPU (cached while the visible set doesn't change)."""
        cam = None if T_cw is None else np.linalg.inv(T_cw)[:3, 3]
        ids = []
        for c in self.part.chunks:
            if c.id not in self.chunks:
                continue
            if T_cw is not None and not ortho and not frustum_visible(np.asarray(c.lo), np.asarray(c.hi), T_cw, K, size_wh):
                continue
            dist = 0.0 if cam is None else float(np.linalg.norm((np.asarray(c.lo) + np.asarray(c.hi)) / 2 - cam))
            ids.append((dist, c.id))
        ids.sort()
        keep, n = [], 0
        for _, i in ids:
            m = len(self.chunks[i]["means"])
            if keep and n + m > self.budget:
                break
            keep.append(i)
            n += m
        key = tuple(sorted(keep))
        if key != self._gpu_key:
            self._gpu = None
            torch.cuda.empty_cache()
            names = self.chunks[keep[0]].keys() if keep else []
            self._gpu = {k: torch.cat([self.chunks[i][k] for i in keep]).to(self.device) for k in names}
            self._gpu_key = key
        return self._gpu

    @torch.no_grad()
    def render_view(self, T_wc: np.ndarray, K: np.ndarray, size_wh, features: bool = True,
                    camera_model: str = "pinhole") -> dict:
        T_cw = np.linalg.inv(T_wc)
        g = self.gather(T_cw, K, size_wh, ortho=camera_model == "ortho")
        if not g:
            w, h = size_wh
            return {"rgb": np.zeros((h, w, 3), np.float32), "depth": np.zeros((h, w), np.float32),
                    "alpha": np.zeros((h, w), np.float32)}
        vm = torch.from_numpy(T_cw).float().to(self.device)[None]
        Kt = torch.from_numpy(np.asarray(K, float)).float().to(self.device)[None]
        feat = g.get("feat") if features and self.codec is not None else None
        r = render(g, vm, Kt, size_wh[0], size_wh[1], self.sh_degree if camera_model == "pinhole" else 0, feat=feat,
                   camera_model=camera_model, packed=False, **self.ropts)
        out = {"rgb": r["rgb"][0].clamp(0, 1).cpu().numpy(), "depth": r["depth"][0, ..., 0].cpu().numpy(),
               "alpha": r["alpha"][0, ..., 0].cpu().numpy()}
        if feat is not None:
            out["feat"] = r["feat"][0]          # stays on the GPU for decoding / scoring
        return out


# ---------------- visualisation helpers ----------------
def colorize_depth(d: np.ndarray, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    v = d[d > 0]
    lo = lo if lo is not None else (np.percentile(v, 2) if len(v) else 0)
    hi = hi if hi is not None else (np.percentile(v, 98) if len(v) else 1)
    x = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    img = cv2.applyColorMap((255 * (1 - x)).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    img[d <= 0] = 0
    return img


class LatentPCA:
    """Fixed 3-component projection of the latent space (fit once on the codec's training latents), so feature
    colours are comparable across views."""

    def __init__(self, feat_dir: Path):
        z = np.load(Path(feat_dir) / "latent.npy")
        self.mu = z.mean(0)
        _, _, vt = np.linalg.svd(z - self.mu, full_matrices=False)
        self.P = vt[:3]
        p = (z - self.mu) @ self.P.T
        self.lo, self.hi = np.percentile(p, 2, 0), np.percentile(p, 98, 0)

    def __call__(self, z: np.ndarray, alpha: np.ndarray | None = None) -> np.ndarray:
        p = (z - self.mu) @ self.P.T
        img = np.clip((p - self.lo) / np.maximum(self.hi - self.lo, 1e-6), 0, 1)
        if alpha is not None:
            img = img * np.clip(alpha, 0, 1)[..., None]
        return (img * 255).astype(np.uint8)


def heat_overlay(rgb: np.ndarray, score: np.ndarray, lo: float = 0.5, hi: float = 1.0) -> np.ndarray:
    s = np.clip((score - lo) / max(hi - lo, 1e-6), 0, 1)
    heat = cv2.applyColorMap((s * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1].astype(np.float32)
    a = (0.25 + 0.6 * s)[..., None]
    return (rgb.astype(np.float32) * (1 - a) + heat * a).astype(np.uint8)


_TEXT_EXTRACTORS: dict = {}


def text_extractor(model: str, device: str = "cuda") -> Extractor:
    """One Extractor per model, kept for the process (the viewer re-encodes a prompt on every edit)."""
    if (model, device) not in _TEXT_EXTRACTORS:
        _TEXT_EXTRACTORS[(model, device)] = Extractor(model, device)
    return _TEXT_EXTRACTORS[(model, device)]


class TextScorer:
    """kind="score": the model's calibrated relevancy (SigLIP sigmoid / CLIP LERF relevancy, Codec.score);
    kind="cosine": raw cosine between the decoded per-pixel feature and the prompt embedding (open-vocabulary,
    uncalibrated: compare within a view, or use an auto range)."""

    def __init__(self, model: SplatModel, queries: list[str], device: str = "cuda", kind: str = "score",
                 template: str = "a photo of {}", keep_model: bool = False):
        self.codec = model.codec
        if self.codec is None or not self.codec.meta.get("has_text"):
            raise ValueError("text queries need a feature set from a CLIP / SigLIP model")
        ex = text_extractor(self.codec.meta["model"], device) if keep_model else Extractor(self.codec.meta["model"], device)
        tmpl = (lambda q: template.format(q)) if "{}" in template else (lambda q: q)  # noqa: E731
        self.text = torch.from_numpy(ex.text([tmpl(q) for q in queries])).to(device)
        self.neg = torch.from_numpy(ex.text([tmpl(q) for q in CANONICAL_NEGATIVES])).to(device)
        self.queries, self.kind = queries, kind
        if not keep_model:
            del ex
            torch.cuda.empty_cache()

    @torch.no_grad()
    def __call__(self, z: torch.Tensor) -> np.ndarray:
        f = self.codec.decode(z.float())
        if self.kind == "cosine":
            return (f @ self.text.T).cpu().numpy()                       # (H, W, Q) in [-1, 1]
        return self.codec.score(f, self.text, self.neg).cpu().numpy()   # (H, W, Q)


def auto_range(score: np.ndarray, alpha: np.ndarray | None = None, lo_pct: float = 50, hi_pct: float = 99.5):
    """Display range of an uncalibrated score (cosine) over the pixels the splat covers."""
    v = score[alpha > 0.5] if alpha is not None and (alpha > 0.5).any() else score.ravel()
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    return float(lo), float(max(hi, lo + 1e-4))


# ---------------- drivers ----------------
def render_views(scene, out: Path, feature: str | None = None, views: list[int] | None = None,
                 queries: list[str] | None = None, video: bool = True, score: str | None = None, log=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = SplatModel(scene, feature)
    log(f"{len(model):,} Gaussians in {len(model.chunks)} chunk(s)")
    pca = LatentPCA(scene.root / "features" / feature) if feature else None
    if score is None:   # dense feature sets: SigLIP / CLIP probabilities of single tokens are tiny; show cosine
        score = "cosine" if model.codec is not None and model.codec.meta.get("pool") == "dense" else "score"
    scorer = TextScorer(model, queries, kind=score) if queries else None
    K, wh = scene.K, scene.size_wh
    views = views if views is not None else [v.idx for v in scene.views]
    frames, psnrs = [], []
    for i in views:
        r = model.render_view(scene.T_wc(i), K, wh)
        gt = scene.image(i)
        rgb = (r["rgb"] * 255).astype(np.uint8)
        d = scene.mask_depth(i)
        m = d > 0
        if m.any():
            mse = np.mean((r["rgb"][m] - gt[m] / 255.0) ** 2)
            psnrs.append(-10 * np.log10(max(mse, 1e-10)))
        tiles = [gt, rgb, colorize_depth(r["depth"] * (r["alpha"] > 0.5))]
        if "feat" in r:
            z = r["feat"].float().cpu().numpy()
            tiles.append(pca(z, r["alpha"]))
            if scorer is not None:
                sc = scorer(r["feat"])
                for q in range(sc.shape[-1]):
                    rng = auto_range(sc[..., q], r["alpha"]) if score == "cosine" else (0.5, 1.0)
                    t = heat_overlay(rgb, sc[..., q], *rng)
                    cv2.putText(t, scorer.queries[q], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    tiles.append(t)
        grid = _grid(tiles)
        cv2.imwrite(str(out / f"{i:06d}.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        frames.append(grid)
    if psnrs:
        log(f"PSNR on depth-valid pixels: mean {np.mean(psnrs):.2f} dB over {len(psnrs)} views")
    if video and len(frames) > 1:
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(str(out / "views.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5, (w, h))
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
    log(f"{len(frames)} views -> {out}")


def _grid(tiles: list[np.ndarray], cols: int = 3) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    tiles = tiles + [np.zeros_like(tiles[0])] * ((-len(tiles)) % cols)
    rows = [np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)]
    return np.concatenate(rows, 0)


def bev_grid(scene, resolution: float | None = None, costmap_dir: Path | None = None, margin: float = 0.5) -> dict:
    """Top-down grid: the saved costmap's (origin, resolution, shape) when there is one, else the scene bounds."""
    if costmap_dir and (Path(costmap_dir) / "costmap.json").is_file():
        cj = json.loads((Path(costmap_dir) / "costmap.json").read_text())
        h, w = cj["shape"]
        return {"origin": cj["origin"], "resolution": cj["resolution"], "shape": [h, w], "source": str(costmap_dir)}
    res = resolution or 0.02
    lo, hi = np.asarray(scene.meta["bounds"]["lo"]) - margin, np.asarray(scene.meta["bounds"]["hi"]) + margin
    w, h = int(np.ceil((hi[0] - lo[0]) / res)), int(np.ceil((hi[1] - lo[1]) / res))
    return {"origin": [float(lo[0]), float(lo[1])], "resolution": res, "shape": [h, w], "source": "scene bounds"}


def render_bev(scene, out: Path, feature: str | None = None, resolution: float | None = None,
               costmap_dir: Path | None = None, queries: list[str] | None = None, log=print):
    """Orthographic render straight down. Row 0 = max y, col 0 = min x: the nav2 map_server / labeler costmap
    convention, so pixel (r, c) here is cell (r, c) of the costmap."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    grid = bev_grid(scene, resolution, costmap_dir)
    (x0, y0), res, (h, w) = grid["origin"], grid["resolution"], grid["shape"]
    y1 = y0 + h * res
    ztop = float(scene.meta["bounds"]["hi"][2]) + 2.0
    # camera: x_c = x - x0, y_c = y1 - y, z_c = ztop - z (looking down -z); u = x_c / res, v = y_c / res
    T_cw = np.array([[1, 0, 0, -x0], [0, -1, 0, y1], [0, 0, -1, ztop], [0, 0, 0, 1]], float)
    K = np.array([[1 / res, 0, 0], [0, 1 / res, 0], [0, 0, 1]], float)
    model = SplatModel(scene, feature)
    r = model.render_view(np.linalg.inv(T_cw), K, (w, h), camera_model="ortho")
    rgb = (r["rgb"] * 255).astype(np.uint8)
    height = np.where(r["alpha"] > 0.5, ztop - r["depth"], np.nan).astype(np.float32)
    cv2.imwrite(str(out / "bev_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    np.save(out / "bev_height.npy", height)
    np.save(out / "bev_alpha.npy", r["alpha"].astype(np.float16))
    hv = np.nan_to_num(height, nan=0.0)
    cv2.imwrite(str(out / "bev_height.png"), cv2.cvtColor(colorize_depth(np.where(np.isfinite(height), hv - np.nanmin(height) + 1e-3, 0)),
                                                          cv2.COLOR_RGB2BGR))
    if "feat" in r:
        z = r["feat"].float().cpu().numpy()
        np.save(out / f"bev_latent_{feature}.npy", z.astype(np.float16))
        pca = LatentPCA(scene.root / "features" / feature)
        cv2.imwrite(str(out / f"bev_feat_{feature}.png"), cv2.cvtColor(pca(z, r["alpha"]), cv2.COLOR_RGB2BGR))
        if queries:
            sc = TextScorer(model, queries)(r["feat"])
            for q, name in enumerate(queries):
                np.save(out / f"bev_score_{_slug(name)}.npy", sc[..., q].astype(np.float16))
                cv2.imwrite(str(out / f"bev_score_{_slug(name)}.png"), cv2.cvtColor(heat_overlay(rgb, sc[..., q]),
                                                                                  cv2.COLOR_RGB2BGR))
    _draw_landmarks(scene, rgb.copy(), grid, out / "bev_landmarks.png")
    (out / "bev.yaml").write_text(
        "image: bev_rgb.png\n"
        f"resolution: {res}\norigin: [{x0:.6f}, {y0:.6f}, 0.0]\n"
        f"# same grid as {grid['source']}; bev_height.npy = surface z (m, world), NaN = empty\n")
    log(f"BEV {w}x{h} @ {res} m ({grid['source']}) -> {out}")


def _draw_landmarks(scene, img: np.ndarray, grid: dict, path: Path):
    (x0, y0), res, (h, w) = grid["origin"], grid["resolution"], grid["shape"]
    col = {"rock": (255, 80, 80), "crater": (80, 160, 255), "flag": (255, 230, 60), "other": (200, 200, 200)}
    for lm in scene.landmarks:
        c = int((lm["xyz"][0] - x0) / res)
        r = int(h - (lm["xyz"][1] - y0) / res)
        cv2.circle(img, (c, r), max(3, int(0.1 / res)), col.get(lm["kind"], (255, 255, 255)), 2)
        cv2.putText(img, lm["name"], (c + 5, r - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")
