"""Stage 2, `features`: one feature vector per (keyframe, mask) from a Hugging Face vision(-language) model,
compressed to a small latent that every Gaussian carries.

Extractors (any `transformers` AutoModel checkpoint works; these names are shortcuts):
    clip-b16        openai/clip-vit-base-patch16              text-aligned (CLIP)
    clip-l14        openai/clip-vit-large-patch14             text-aligned (CLIP)
    siglip-b16      google/siglip-base-patch16-224            text-aligned (SigLIP, sigmoid scores)
    siglip2-b16     google/siglip2-base-patch16-224           text-aligned (SigLIP 2)
    siglip2-so400m  google/siglip2-so400m-patch14-384         text-aligned, large
    dinov2-b        facebook/dinov2-base                      visual only (no text queries), patch pooling
    hf:<repo id>    anything else AutoModel loads; the family is detected from the modules it has

Pooling over each mask:
    crop    the mask's bounding box (padded, square), pixels outside the mask set to the dataset mean colour,
            through the image tower -> the model's global (text-aligned) embedding. One forward per mask.
    patch   one forward per keyframe at `dense_size`; patch tokens are pooled with the mask's area weights:
              CLIP:   MaskCLIP tokens (last block's value path -> projection, text-aligned), area-weighted mean
              SigLIP: the attention-pooling head with its keys restricted to the mask (log-area attention bias)
              DINO:   mean of tokens
    both    mean of the L2-normalised crop and patch vectors (needs both to live in the same space: CLIP / SigLIP)
    dense   no masks: every patch token of every (non-held-out) view, in the text-aligned space where the model has
            one (CLIP: MaskCLIP tokens; SigLIP: each token through the attention-pooling head as if it were the only
            key, i.e. the head's value path + MLP; DINO: raw tokens). Makes the whole splat text-searchable, not just
            the labelled objects. Output: dense/000000.npy (gh, gw, d) float16 latent maps instead of targets/.

Overlaps: things are drawn over stuff and smaller masks over larger ones, so every pixel has at most one segment.

Output (`<scene>/features/<name>/`):
    meta.json            model, pooling, dims, PCA explained variance, text scoring (logit scale / bias)
    segments.json        per segment: view, clip frame, COCO annotation id, category, track id, tag, area
    table.npy            (S, D) float16 L2-normalised features
    codec.npz            PCA: mean (D,), components (d, D); latent = (f - mean) @ components.T
    latent.npy           (S, d) float32 training targets
    targets/000000.png   uint16 segment index + 1 per pixel at the scene's training size (0 = no supervision)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from labeler.store import decode

from .geometry import to_raw

MODELS = {
    "clip-b16": "openai/clip-vit-base-patch16",
    "clip-l14": "openai/clip-vit-large-patch14",
    "siglip-b16": "google/siglip-base-patch16-224",
    "siglip2-b16": "google/siglip2-base-patch16-224",
    "siglip2-so400m": "google/siglip2-so400m-patch14-384",
    "dinov2-b": "facebook/dinov2-base",
}
POOLS = ("crop", "patch", "both", "dense")


def resolve_model(name: str) -> str:
    if name.startswith("hf:"):
        return name[3:]
    if name in MODELS:
        return MODELS[name]
    if "/" in name:
        return name
    raise KeyError(f"unknown model {name!r}; use one of {list(MODELS)} or hf:<repo id>")


def feature_name(model: str, pool: str) -> str:
    return f"{model.removeprefix('hf:').replace('/', '--')}_{pool}"


class Extractor:
    """Wraps a transformers checkpoint behind three calls: crops -> (N, D), dense(image) -> tokens, text -> (M, D)."""

    def __init__(self, model: str, device: str = "cuda", dtype=torch.float16):
        from transformers import AutoModel, AutoProcessor

        self.repo = resolve_model(model)
        self.device = device
        self.dtype = dtype if device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(self.repo, dtype=self.dtype).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(self.repo)
        m = self.model
        vm = getattr(m, "vision_model", None)
        if vm is not None and hasattr(m, "visual_projection"):
            self.family = "clip"
        elif vm is not None and hasattr(vm, "head"):
            self.family = "siglip"
        else:
            self.family = "dino"
            vm = m
        self.vision = vm
        cfg = getattr(m.config, "vision_config", m.config)
        self.patch = int(cfg.patch_size)
        self.image_size = int(cfg.image_size) if isinstance(cfg.image_size, int) else int(cfg.image_size[0])
        self.n_prefix = (0 if self.family == "siglip" else 1) + int(getattr(cfg, "num_register_tokens", 0) or 0)
        ip = getattr(self.processor, "image_processor", self.processor)
        self.mean = np.asarray(getattr(ip, "image_mean", [0.5, 0.5, 0.5]), np.float32)
        self.std = np.asarray(getattr(ip, "image_std", [0.5, 0.5, 0.5]), np.float32)
        self.has_text = self.family in ("clip", "siglip")
        ls = getattr(m, "logit_scale", None)
        lb = getattr(m, "logit_bias", None)
        self.logit_scale = float(ls.exp().item()) if ls is not None else None
        self.logit_bias = float(lb.item()) if lb is not None else None

    # ---- pre-processing ----
    def _pixels(self, imgs: list[np.ndarray], size_hw: tuple[int, int]) -> torch.Tensor:
        h, w = size_hw
        x = np.stack([cv2.resize(i, (w, h), interpolation=cv2.INTER_AREA if i.shape[0] > h else cv2.INTER_CUBIC)
                      for i in imgs]).astype(np.float32) / 255.0
        x = (x - self.mean) / self.std
        return torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device, self.dtype)

    @staticmethod
    def _out(o) -> torch.Tensor:
        return o if torch.is_tensor(o) else o.pooler_output

    # ---- global embeddings of crops ----
    @torch.inference_mode()
    def crops(self, crops: list[np.ndarray], batch: int = 32) -> np.ndarray:
        out = []
        s = self.image_size
        for i in range(0, len(crops), batch):
            px = self._pixels(crops[i:i + batch], (s, s))
            if self.family == "dino":
                f = self.model(pixel_values=px).last_hidden_state[:, 0]
            else:
                f = self._out(self.model.get_image_features(pixel_values=px))
            out.append(F.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.dim))

    # ---- patch tokens of one image, pooled by masks ----
    @torch.inference_mode()
    def pooled(self, image: np.ndarray, masks: list[np.ndarray], dense_size: int) -> np.ndarray:
        h, w = image.shape[:2]
        sc = dense_size / min(h, w)
        gh, gw = max(1, round(h * sc / self.patch)), max(1, round(w * sc / self.patch))
        px = self._pixels([image], (gh * self.patch, gw * self.patch))
        kw = {} if self.family == "dino" else {"interpolate_pos_encoding": True}
        if self.family == "clip":
            hs = self._maskclip_tokens(px)                                                # (1, T, D) text space
        else:
            hs = self.vision(pixel_values=px, **kw).last_hidden_state[:, self.n_prefix:]   # (1, T, C)
        hs = hs[:, -gh * gw:]
        wts = np.stack([cv2.resize(m.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) for m in masks])
        wts = torch.from_numpy(wts.reshape(len(masks), -1)).to(self.device, torch.float32)
        empty = wts.sum(1) < 1e-6
        if empty.any():  # tiny masks: fall back to the token under the mask's centroid
            for k in torch.nonzero(empty).flatten().tolist():
                v, u = np.nonzero(masks[k])
                wts[k, int(v.mean() * gh / h) * gw + int(u.mean() * gw / w)] = 1.0
        if self.family == "siglip":
            f = self._siglip_masked_head(hs.expand(len(masks), -1, -1), wts)
        else:
            f = (wts @ hs[0].float()) / wts.sum(1, keepdim=True)
        return F.normalize(f.float(), dim=-1).cpu().numpy()

    def _maskclip_tokens(self, px: torch.Tensor) -> torch.Tensor:
        """MaskCLIP (Zhou et al., ECCV 2022): dense text-aligned CLIP tokens. The last block's query / key path is
        dropped (as are its residual and MLP); each token's value embedding goes through out_proj, post_layernorm and
        visual_projection like the pooled token does. Raw patch tokens are not text-aligned in CLIP."""
        vm = self.vision
        o = vm(pixel_values=px, interpolate_pos_encoding=True, output_hidden_states=True)
        h = o.hidden_states[-2][:, 1:]                       # input of the last encoder layer, patch tokens
        layer = vm.encoder.layers[-1]
        v = layer.self_attn.out_proj(layer.self_attn.v_proj(layer.layer_norm1(h)))
        return self.model.visual_projection(vm.post_layernorm(v))

    # ---- dense, text-aligned tokens of one image ----
    @torch.inference_mode()
    def dense(self, image: np.ndarray, dense_size: int) -> torch.Tensor:
        """(gh, gw, D) L2-normalised tokens, short side resized to dense_size (patch grid as in `pooled`)."""
        h, w = image.shape[:2]
        sc = dense_size / min(h, w)
        gh, gw = max(1, round(h * sc / self.patch)), max(1, round(w * sc / self.patch))
        px = self._pixels([image], (gh * self.patch, gw * self.patch))
        if self.family == "clip":
            t = self._maskclip_tokens(px)[0]
        elif self.family == "siglip":
            hs = self.vision(pixel_values=px, interpolate_pos_encoding=True).last_hidden_state[0]
            t = self._siglip_value_tokens(hs)
        else:
            t = self.vision(pixel_values=px).last_hidden_state[0, self.n_prefix:]
        return F.normalize(t[-gh * gw:].float(), dim=-1).reshape(gh, gw, -1)

    def _siglip_value_tokens(self, hs: torch.Tensor) -> torch.Tensor:
        """Per-token SigLIP embedding: the attention-pooling head with attention restricted to that one token (softmax
        over a single key = 1), so probe and keys drop out: out_proj(v_proj(token)), then the head's residual MLP."""
        head = self.vision.head
        a = head.attention
        e = a.embed_dim
        x = a.out_proj(F.linear(hs, a.in_proj_weight[2 * e:], a.in_proj_bias[2 * e:]))
        return x + head.mlp(head.layernorm(x))

    def _siglip_masked_head(self, hs: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
        head = self.vision.head
        b = hs.shape[0]
        probe = head.probe.repeat(b, 1, 1)
        bias = torch.log(wts.clamp_min(1e-6)).to(hs.dtype)                       # (B, T)
        bias = bias[:, None, None, :].expand(b, head.attention.num_heads, 1, -1).reshape(b * head.attention.num_heads, 1, -1)
        x = head.attention(probe, hs, hs, attn_mask=bias, need_weights=False)[0]
        x = x + head.mlp(head.layernorm(x))
        return x[:, 0]

    # ---- text ----
    @torch.inference_mode()
    def text(self, prompts: list[str]) -> np.ndarray:
        if not self.has_text:
            raise ValueError(f"{self.repo} has no text tower")
        kw = {"padding": "max_length", "max_length": 64} if self.family == "siglip" else {"padding": True}
        tok = self.processor(text=prompts, return_tensors="pt", truncation=True, **kw)
        tok = {k: v.to(self.device) for k, v in tok.items() if k in ("input_ids", "attention_mask")}
        f = self._out(self.model.get_text_features(**tok))
        return F.normalize(f.float(), dim=-1).cpu().numpy()

    @property
    def dim(self) -> int:
        if self.family == "clip":
            return int(self.model.config.projection_dim)
        cfg = getattr(self.model.config, "vision_config", self.model.config)
        return int(cfg.hidden_size)


# ---------------- masks of a scene's keyframes ----------------
@dataclass
class Segment:
    view: int
    clip_idx: int
    ann_id: int
    category: str
    track_id: int | None
    tag: str
    isthing: bool
    area: int


def keyframe_masks(scene) -> dict[int, list[tuple[Segment, np.ndarray]]]:
    """{scene view: [(segment, mask in the training camera)]} for every annotated view, in draw order
    (stuff first, then larger before smaller), from the clip's annotations.json."""
    from .scene import frame_key

    clip, label = scene.clip, scene.label_clip
    ann = json.loads((label.root / "annotations.json").read_text())
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    # label clip frame -> scene clip frame by source index (same clip: identity)
    keymap = {frame_key(clip, i): i for i in range(len(clip))}
    by_frame: dict[int, list[dict]] = {}
    for a in ann["annotations"]:
        f = keymap.get(frame_key(label, a["image_id"]))
        if f is not None:
            by_frame.setdefault(f, []).append(a)
    und = scene.undistorter()
    rot = label.rotation_deg
    out = {}
    for v in scene.views:
        if v.clip_idx not in by_frame:
            continue
        segs = []
        for a in by_frame[v.clip_idx]:
            m = und.labels(to_raw(decode(a["segmentation"]), rot))
            if m.sum() < 4:
                continue
            segs.append((Segment(v.idx, v.clip_idx, a["id"], cats.get(a["category_id"], "?"), a.get("track_id"),
                                 a.get("tag", ""), bool(a.get("isthing", 1)), int(m.sum())), m))
        segs.sort(key=lambda s: (s[0].isthing, -s[0].area))
        if segs:
            out[v.idx] = segs
    return out


def masked_crop(img: np.ndarray, mask: np.ndarray, fill: np.ndarray, pad: float = 0.15, bg: str = "fill") -> np.ndarray:
    v, u = np.nonzero(mask)
    v0, v1, u0, u1 = v.min(), v.max() + 1, u.min(), u.max() + 1
    s = int(max(v1 - v0, u1 - u0) * (1 + 2 * pad)) + 2
    cv_, cu = (v0 + v1) // 2, (u0 + u1) // 2
    h, w = mask.shape
    canvas = np.empty((s, s, 3), np.uint8)
    canvas[:] = fill
    sv0, su0 = cv_ - s // 2, cu - s // 2
    a0, b0 = max(sv0, 0), max(su0, 0)
    a1, b1 = min(sv0 + s, h), min(su0 + s, w)
    patch = img[a0:a1, b0:b1].copy()
    if bg == "fill":
        patch[~mask[a0:a1, b0:b1]] = fill
    canvas[a0 - sv0:a1 - sv0, b0 - su0:b1 - su0] = patch
    return canvas


def extract(scene, model: str = "clip-b16", pool: str = "crop", latent_dim: int = 16, dense_size: int = 448,
            crop_bg: str = "fill", device: str = "cuda", name: str | None = None, log=print) -> Path:
    if pool not in POOLS:
        raise ValueError(f"pool must be one of {POOLS}")
    name = name or feature_name(model, pool)
    out = scene.root / "features" / name
    (out / "targets").mkdir(parents=True, exist_ok=True)
    kf = keyframe_masks(scene)
    if not kf:
        raise ValueError("no annotated keyframes in this scene (label the clip first)")
    log(f"{sum(len(s) for s in kf.values())} masks on {len(kf)} keyframes")
    ex = Extractor(model, device)
    if pool == "both" and not ex.has_text:
        raise ValueError("pool=both needs a CLIP / SigLIP model (crop and patch vectors in one space)")
    log(f"{ex.repo}: family {ex.family}, dim {ex.dim}, patch {ex.patch}, text {'yes' if ex.has_text else 'no'}")
    fill = np.median(np.stack([scene.image(v).reshape(-1, 3)[::97] for v in list(kf)[:20]]).reshape(-1, 3), 0)
    fill = fill.astype(np.uint8)
    segs, feats = [], []
    w, h = scene.size_wh
    rot = scene.clip.rotation_deg
    for n, (vi, lst) in enumerate(kf.items()):
        img = scene.image(vi)
        masks = [m for _, m in lst]
        # the encoder sees the scene upright (clip orientation: raw rotated back for upside-down mounts); the
        # per-mask vectors are orientation-free, so the raw-orientation targets below are unaffected
        up_img, up_masks = to_raw(img, rot), [to_raw(m, rot) for m in masks]
        parts = []
        if pool in ("crop", "both"):
            parts.append(ex.crops([masked_crop(up_img, m, fill, bg=crop_bg) for m in up_masks]))
        if pool in ("patch", "both"):
            parts.append(ex.pooled(up_img, up_masks, dense_size))
        f = parts[0] if len(parts) == 1 else sum(parts) / len(parts)
        f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-8
        tgt = np.zeros((h, w), np.uint16)
        for (s, m), fv in zip(lst, f):
            tgt[m] = len(segs) + 1
            segs.append(s)
            feats.append(fv)
        cv2.imwrite(str(out / "targets" / f"{vi:06d}.png"), tgt)
        if (n + 1) % 20 == 0 or n + 1 == len(kf):
            log(f"  {n + 1}/{len(kf)} keyframes, {len(segs)} segments")
    table = np.stack(feats).astype(np.float32)
    mean, comps, evr = pca(table, latent_dim)
    latent = (table - mean) @ comps.T
    np.save(out / "table.npy", table.astype(np.float16))
    np.save(out / "latent.npy", latent.astype(np.float32))
    np.savez(out / "codec.npz", mean=mean, components=comps)
    (out / "segments.json").write_text(json.dumps([s.__dict__ for s in segs], indent=0))
    recon = latent @ comps + mean
    cos = np.sum(F.normalize(torch.from_numpy(recon), dim=-1).numpy() * table, 1)
    meta = {"name": name, "model": model, "repo": ex.repo, "family": ex.family, "pool": pool, "dim": int(table.shape[1]),
            "latent_dim": int(comps.shape[0]), "explained_variance": float(evr), "recon_cos_mean": float(cos.mean()),
            "recon_cos_min": float(cos.min()), "n_segments": len(segs), "n_keyframes": len(kf),
            "dense_size": dense_size, "crop_bg": crop_bg, "has_text": ex.has_text,
            "logit_scale": ex.logit_scale, "logit_bias": ex.logit_bias,
            "categories": sorted({s.category for s in segs})}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"PCA {table.shape[1]} -> {comps.shape[0]}: {evr:.1%} variance, reconstruction cos mean {cos.mean():.3f} "
        f"(min {cos.min():.3f}) -> {out}")
    del ex
    torch.cuda.empty_cache()
    return out


def extract_dense(scene, model: str = "siglip2-b16", latent_dim: int = 32, dense_size: int = 512,
                  device: str = "cuda", name: str | None = None, max_pca_tokens: int = 400_000, log=print) -> Path:
    """`features --pool dense`: text-aligned patch tokens of every training view (scene.json "holdout" views are
    skipped, so they stay unseen), a PCA codec over all of them, and one latent map per view."""
    name = name or feature_name(model, "dense")
    out = scene.root / "features" / name
    (out / "dense").mkdir(parents=True, exist_ok=True)
    hold = set(scene.meta.get("holdout", []))
    views = [v.idx for v in scene.views if v.idx not in hold]
    ex = Extractor(model, device)
    log(f"{ex.repo}: family {ex.family}, dim {ex.dim}, patch {ex.patch}, text {'yes' if ex.has_text else 'no'}; "
        f"dense tokens of {len(views)} views ({len(hold)} held out), short side {dense_size} px")
    rot = scene.clip.rotation_deg
    maps = []
    for n, vi in enumerate(views):
        f = ex.dense(to_raw(scene.image(vi), rot), dense_size)          # the encoder sees the scene upright
        if rot == 180:
            f = torch.flip(f, (0, 1))                                     # back to the raw orientation of the scene
        maps.append(f.half().cpu())
        if (n + 1) % 25 == 0 or n + 1 == len(views):
            log(f"  {n + 1}/{len(views)} views, grid {tuple(f.shape[:2])}")
    text_meta = {"family": ex.family, "has_text": ex.has_text, "logit_scale": ex.logit_scale, "logit_bias": ex.logit_bias}
    del ex
    torch.cuda.empty_cache()
    D = maps[0].shape[-1]
    allt = torch.cat([m.reshape(-1, D) for m in maps])
    rng = np.random.default_rng(0)
    pick = rng.choice(len(allt), min(max_pca_tokens, len(allt)), replace=False)
    sample = allt[torch.from_numpy(pick)].float().numpy()
    mean, comps, evr = pca(sample, latent_dim)
    for vi, f in zip(views, maps):
        z = (f.float().numpy() - mean) @ comps.T
        np.save(out / "dense" / f"{vi:06d}.npy", z.astype(np.float16))
    zs = (sample - mean) @ comps.T
    np.save(out / "latent.npy", zs[:50_000].astype(np.float32))         # for LatentPCA colours
    np.savez(out / "codec.npz", mean=mean, components=comps)
    cos = np.sum(F.normalize(torch.from_numpy(zs @ comps + mean), dim=-1).numpy() * sample, 1)
    meta = {"name": name, "model": model, "repo": resolve_model(model), "pool": "dense", "dim": int(D), "latent_dim": int(comps.shape[0]), "explained_variance": float(evr),
            "recon_cos_mean": float(cos.mean()), "recon_cos_min": float(cos.min()), "n_segments": 0,
            "n_views": len(views), "n_tokens": int(len(allt)), "grid": list(maps[0].shape[:2]), "dense_size": dense_size,
            "holdout": sorted(hold), "categories": []}
    meta.update(text_meta)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"PCA {D} -> {comps.shape[0]}: {evr:.1%} variance, reconstruction cos mean {cos.mean():.3f} "
        f"(min {cos.min():.3f}) over {len(allt):,} tokens -> {out}")
    return out


def pca(x: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray, float]:
    mean = x.mean(0)
    xc = x - mean
    d = int(min(d, len(x) - 1, x.shape[1])) if len(x) > 1 else 1
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    var = s ** 2
    return mean.astype(np.float32), vt[:d].astype(np.float32), float(var[:d].sum() / max(var.sum(), 1e-12))


class Codec:
    """Latent <-> feature space, and text scoring, for one feature set."""

    def __init__(self, feat_dir: Path):
        self.dir = Path(feat_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        c = np.load(self.dir / "codec.npz")
        self.mean, self.components = c["mean"], c["components"]

    @property
    def latent_dim(self) -> int:
        return int(self.components.shape[0])

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """(..., d) -> (..., D) L2-normalised."""
        C = torch.as_tensor(self.components, device=z.device, dtype=z.dtype)
        mu = torch.as_tensor(self.mean, device=z.device, dtype=z.dtype)
        return F.normalize(z @ C + mu, dim=-1)

    def score(self, feats: torch.Tensor, text: torch.Tensor, negatives: torch.Tensor | None = None) -> torch.Tensor:
        """Per-pixel relevancy (..., Q) in [0, 1] of decoded features against text embeddings (Q, D).
        SigLIP: sigmoid(scale * cos + bias), the model's own calibrated probability.
        CLIP: LERF relevancy, min over canonical negatives of softmax([pos, neg]) at the CLIP temperature."""
        sim = feats @ text.T
        if self.meta["family"] == "siglip" and self.meta.get("logit_scale") is not None:
            return torch.sigmoid(self.meta["logit_scale"] * sim + (self.meta.get("logit_bias") or 0.0))
        t = self.meta.get("logit_scale") or 100.0
        if negatives is None or not len(negatives):
            return sim
        sn = feats @ negatives.T                                         # (..., N)
        p = torch.softmax(torch.stack([sim[..., :, None].expand(*sim.shape, sn.shape[-1]),
                                       sn[..., None, :].expand(*sim.shape, sn.shape[-1])], -1) * t / 10, -1)[..., 0]
        return p.min(-1).values


CANONICAL_NEGATIVES = ["object", "things", "stuff", "texture"]
