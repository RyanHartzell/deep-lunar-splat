"""Foundation-model features of the label classes: anchors from labelled frames, then anchor-similarity segmentation of
splat renders, scored like `semlift.segeval`. Runs in this repo's .venv (no extra packages; weights from the local caches).

Backbones (dense patch features, --models):
  dinov2   DINOv2 ViT-S/14 + registers (torch hub cache, facebookresearch/dinov2), 14 px patches
  siglip2  SigLIP2 B/16 vision tower (HF cache, google/siglip2-base-patch16-224) with interpolated position embeddings
Each frame is resized so its long side is --res <model>=<px> (rounded to the patch size), giving e.g. a 74 x 42 DINOv2 grid
for a 16:9 frame at 1036 px.

  python -m semlift.vlfeat anchors --clip CLIP [CLIP ...] --out data/vlfeat/anchors
      a) for every labelled frame and every rock / crater instance: the mask-averaged patch feature (patches weighted by
         the fraction of their area inside the mask, L2-normalised). Anchor = normalised centroid of a class's features.
         Background prototypes = spherical k-means (--bg-protos) of unlabelled patches. PCA and t-SNE plots per model
         (SVG + PNG), separability stats.                          -> <out>/<model>/{features.npz, anchors.npz, stats.json,
                                                                       pca.svg, tsne.svg, embedding.png}
  python -m semlift.vlfeat eval --segeval data/segeval/gopro --clip CLIP --anchors data/vlfeat/anchors --out data/vlfeat/gopro
      b) dense features of every render (and source frame, as the control) of a segeval run; cosine similarity of every
         patch to each class anchor and (max over) the background prototypes;
      c) per pixel softmax over {background, classes} at --temperature, upsampled to full resolution; prediction = argmax.
         Scored with segeval's Evaluator: IoU / Dice / precision / recall, pixel AP (softmax probability as the score),
         instance AP (connected components of the prediction, score = mean probability).
                                                                    -> <out>/<model>/{metrics.json, per_frame.csv, panels/},
                                                                       <out>/summary.json
Pixel alignment (cheap): patch similarities are upsampled with a colour guided filter on the frame (--upsample guided,
--guide-radius 16 px, --guide-eps 1e-4: boundaries snap to image edges for the cost of a few box filters), and --shift N
averages N^2 sub-patch-shifted passes into an N x denser grid (worth it for SigLIP2: --shift 2 = 4x its backbone cost).
Similarities are cached at patch resolution (<out>/<model>/sims_<kind>.npz), so changing --temperature / --min-area only
re-runs the scoring.
"""
import argparse, json, os, sys, time
from pathlib import Path
import cv2
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from semlift.segeval import Evaluator, log, read_json, write_json, labelled_stems, print_table      # noqa: E402

CLASS_COLORS = {"rock": (230, 85, 40), "crater": (40, 140, 230), "background": (150, 150, 150)}
MARKERS = ["circle", "square", "triangle", "diamond"]


# ----------------------------------------------------------------------------------------------------------- backbones
class Backbone:
    name, patch, default_res = "", 16, 896

    def size(self, H, W, res):
        s = res / max(H, W)
        return max(1, round(H * s / self.patch)) * self.patch, max(1, round(W * s / self.patch)) * self.patch

    def prep(self, rgb, res, mean, std):
        import torch
        h, w = self.size(*rgb.shape[:2], res)
        x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = (x - np.float32(mean)) / np.float32(std)
        return torch.from_numpy(x).permute(2, 0, 1)[None].cuda(), h // self.patch, w // self.patch


    def dense(self, rgb, res, shift=1):
        """Patch features on a grid `shift` x denser: the image is translated by sub-patch offsets (centred on 0) and the
        `shift`^2 feature grids are interleaved, so cell k of the dense grid is centred at (k + 0.5) * patch / shift.
        Costs shift^2 forward passes."""
        if shift <= 1:
            return self(rgb, res)
        import torch
        H, W = rgb.shape[:2]; h, w = self.size(H, W, res)
        sx, sy = self.patch * W / w / shift, self.patch * H / h / shift          # one sub-step, in original pixels
        out = None
        for dy in range(shift):
            for dx in range(shift):
                ox, oy = (dx - (shift - 1) / 2) * sx, (dy - (shift - 1) / 2) * sy
                img = cv2.warpAffine(rgb, np.float32([[1, 0, -ox], [0, 1, -oy]]), (W, H), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT)
                F = self(img, res)
                if out is None:
                    out = torch.empty(F.shape[0] * shift, F.shape[1] * shift, F.shape[2], device=F.device)
                out[dy::shift, dx::shift] = F
        return out


class DinoV2(Backbone):
    name, patch, default_res = "dinov2", 14, 1036

    def __init__(self, arch="dinov2_vits14_reg"):
        import torch
        repo = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
        self.m = (torch.hub.load(str(repo), arch, source="local", pretrained=True) if repo.exists()
                  else torch.hub.load("facebookresearch/dinov2", arch)).cuda().eval()

    def __call__(self, rgb, res):
        import torch
        x, h, w = self.prep(rgb, res, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            f = self.m.forward_features(x)["x_norm_patchtokens"]
        return f[0].float().reshape(h, w, -1)


class SigLIP2(Backbone):
    name, patch, default_res = "siglip2", 16, 896

    def __init__(self, ckpt="google/siglip2-base-patch16-224"):
        from transformers import SiglipVisionModel
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()            # the checkpoint also has the text tower: "unexpected keys"
        self.m = SiglipVisionModel.from_pretrained(ckpt).cuda().eval()

    def __call__(self, rgb, res):
        import torch
        x, h, w = self.prep(rgb, res, 0.5, 0.5)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            f = self.m(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state
        return f[0].float().reshape(h, w, -1)


BACKBONES = {"dinov2": DinoV2, "siglip2": SigLIP2}


def parse_res(items, models):
    res = {m: BACKBONES[m].default_res for m in models}
    for it in items or []:
        k, v = it.split("="); res[k] = int(v)
    return res


# -------------------------------------------------------------------------------------------------------------- math
def l2n(x, axis=-1):
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-8)


def spherical_kmeans(X, k, iters=50, seed=0):
    import torch
    X = torch.nn.functional.normalize(torch.as_tensor(X, dtype=torch.float32, device="cuda"), dim=1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = X[torch.randperm(len(X), generator=g)[:k].cuda()].clone()
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        C = torch.nn.functional.normalize(torch.zeros_like(C).index_add_(0, a, X), dim=1)
    return C.cpu().numpy()


def pca2(X):
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    ev = S ** 2 / np.sum(S ** 2)
    return (lambda Y: (Y - mu) @ Vt[:2].T), ev[:2]


def tsne(X, perplexity=30.0, iters=1000, seed=0):
    """Exact t-SNE (van der Maaten 2008) on cosine distances, in torch. Fine for a few thousand points."""
    import torch
    torch.manual_seed(seed)
    X = torch.nn.functional.normalize(torch.as_tensor(X, dtype=torch.float32, device="cuda"), dim=1)
    n = len(X)
    D = (1 - X @ X.T).clamp_min(0) ** 2 * 4                         # squared chord distance on the sphere
    D.fill_diagonal_(0)
    lo, hi = torch.full((n,), 1e-10, device="cuda"), torch.full((n,), 1e10, device="cuda")
    beta = torch.ones(n, device="cuda"); target = np.log(perplexity)
    eye = torch.eye(n, device="cuda", dtype=torch.bool)
    for _ in range(64):                                             # per-point bandwidth: binary search on entropy
        P = torch.exp(-D * beta[:, None]).masked_fill(eye, 0)
        sP = P.sum(1).clamp_min(1e-12)
        H = torch.log(sP) + beta * (D * P).sum(1) / sP
        big = H > target
        lo = torch.where(big, beta, lo); hi = torch.where(big, hi, beta)
        beta = torch.where(hi < 1e9, (lo + hi) / 2, beta * 2)
    P = P / sP[:, None]; P = (P + P.T) / (2 * n); P = P.clamp_min(1e-12)
    Y = torch.randn(n, 2, device="cuda") * 1e-4
    vel = torch.zeros_like(Y); lr = max(n / 12 / 4, 50.0)
    for it in range(iters):
        ex = 12.0 if it < 250 else 1.0
        d2 = torch.cdist(Y, Y) ** 2
        W = 1 / (1 + d2); W = W.masked_fill(eye, 0)
        Q = (W / W.sum()).clamp_min(1e-12)
        G = 4 * (((ex * P - Q) * W)[:, :, None] * (Y[:, None] - Y[None])).sum(1)
        mom = 0.5 if it < 250 else 0.8
        vel = mom * vel - lr * G
        Y = Y + vel; Y = Y - Y.mean(0)
    return Y.cpu().numpy()


# ----------------------------------------------------------------------------------------------------------- plotting
def scatter(path_svg, panels, title, legend):
    """panels: [(subtitle, xy (N, 2), colors [(r,g,b)], markers [str], sizes [float], [labels for stars])]. Writes an SVG and
    returns a PNG-ready uint8 image of the same plot (cv2), so the plot can be checked without a browser."""
    P, S, M = 520, 470, 40
    Wt, Ht = M + len(panels) * (P + M), S + 2 * M + 62
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{Wt}" height="{Ht}" font-family="sans-serif">',
           f'<rect width="100%" height="100%" fill="white"/>', f'<text x="{M}" y="26" font-size="17" font-weight="bold">{title}</text>']
    png = np.full((Ht, Wt, 3), 255, np.uint8)
    cv2.putText(png, title, (M, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    for pi, (sub, xy, cols, mks, szs) in enumerate(panels):
        x0, y0 = M + pi * (P + M), 2 * M
        lo, hi = xy.min(0), xy.max(0); span = np.maximum(hi - lo, 1e-9)
        uv = np.stack([x0 + 10 + (xy[:, 0] - lo[0]) / span[0] * (P - 20), y0 + S - 10 - (xy[:, 1] - lo[1]) / span[1] * (S - 20)], 1)
        svg.append(f'<rect x="{x0}" y="{y0}" width="{P}" height="{S}" fill="none" stroke="#bbb"/>')
        svg.append(f'<text x="{x0}" y="{y0 - 8}" font-size="14">{sub}</text>')
        cv2.rectangle(png, (x0, y0), (x0 + P, y0 + S), (190, 190, 190), 1)
        cv2.putText(png, sub, (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        order = np.argsort(szs, kind="stable")               # stars (big) last, on top
        for i in order:
            (u, v), c, mk, r = uv[i], cols[i], mks[i], szs[i]
            fill = "rgb(%d,%d,%d)" % c; op = 0.55 if r < 8 else 1.0
            stroke = ' stroke="black" stroke-width="1.5"' if r >= 8 else ""
            if mk == "star":
                pts = [(u + r * np.cos(a) * (1 if j % 2 == 0 else 0.45), v - r * np.sin(a) * (1 if j % 2 == 0 else 0.45))
                       for j, a in enumerate(np.pi / 2 + np.arange(10) * np.pi / 5)]
                svg.append(f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="{fill}"{stroke}/>')
                cv2.fillPoly(png, [np.array(pts, np.int32)], c); cv2.polylines(png, [np.array(pts, np.int32)], True, (0, 0, 0), 1, cv2.LINE_AA)
            elif mk == "square":
                svg.append(f'<rect x="{u - r:.1f}" y="{v - r:.1f}" width="{2 * r:.1f}" height="{2 * r:.1f}" fill="{fill}" fill-opacity="{op}"{stroke}/>')
                cv2.rectangle(png, (int(u - r), int(v - r)), (int(u + r), int(v + r)), c, -1)
            elif mk == "triangle":
                pts = [(u, v - r * 1.2), (u - r, v + r * 0.8), (u + r, v + r * 0.8)]
                svg.append(f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="{fill}" fill-opacity="{op}"{stroke}/>')
                cv2.fillPoly(png, [np.array(pts, np.int32)], c)
            else:
                svg.append(f'<circle cx="{u:.1f}" cy="{v:.1f}" r="{r:.1f}" fill="{fill}" fill-opacity="{op}"{stroke}/>')
                cv2.circle(png, (int(u), int(v)), int(max(r, 1)), c, -1, cv2.LINE_AA)
    x, yl = M, Ht - 42
    for text, c, mk in legend:
        if x + 20 + 7.5 * len(text) > Wt - M:
            x, yl = M, yl + 20
        if mk is not None:
            svg.append(f'<rect x="{x}" y="{yl - 11}" width="12" height="12" fill="rgb{c}"/>')
            cv2.rectangle(png, (x, yl - 11), (x + 12, yl + 1), c, -1)
            x += 17
        svg.append(f'<text x="{x}" y="{yl}" font-size="13">{text}</text>')
        cv2.putText(png, text, (x, yl), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        x += 14 + int(7.5 * len(text))
    svg.append("</svg>")
    Path(path_svg).write_text("\n".join(svg))
    return png


# ------------------------------------------------------------------------------------------------------------ anchors
def mask_pool(F, weights):
    """F (h, w, D) torch; weights (n, h, w) numpy area fractions -> (n, D) numpy weighted means."""
    import torch
    Wt = torch.from_numpy(weights.reshape(len(weights), -1).astype(np.float32)).cuda()
    return ((Wt @ F.reshape(-1, F.shape[-1])) / Wt.sum(1, keepdim=True).clamp_min(1e-6)).cpu().numpy()


def short_name(clip):
    """data/labels/GOPRO__scan/video/... -> GOPRO__scan; .../mastcam_bags_2026-12-03T19-48-05/... -> mastcam 2026-12-03."""
    parts = Path(clip).resolve().parts
    top = parts[parts.index("labels") + 1] if "labels" in parts and parts.index("labels") + 1 < len(parts) else Path(clip).name
    return top.replace("mastcam_bags_", "mastcam ").split("T")[0] if top.startswith("mastcam_bags_") else top


def cmd_anchors(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = parse_res(a.res, a.models)
    exclude = set()
    for d in a.exclude_segeval or []:
        M = read_json(Path(d) / "mapping.json")
        exclude |= {(os.path.abspath(M["meta"]["label_clip"]), v["label_frame"]) for v in M["views"] if a.exclude_split in ("all", v["split"])}
    frames = []                                                     # (clip index, clip, stem)
    for ci, clip in enumerate(a.clip):
        stems = sorted(labelled_stems(clip, a.include_empty))[::a.frame_stride]
        kept = [s for s in stems if (os.path.abspath(clip), s) not in exclude]
        log(f"anchors: {clip}: {len(kept)} labelled frames" + (f" ({len(stems) - len(kept)} excluded)" if len(kept) < len(stems) else ""))
        frames += [(ci, clip, s) for s in kept]
    clip_names = a.clip_names or [short_name(c) for c in a.clip]
    assert len(clip_names) == len(a.clip), "--clip-names: one per --clip"
    summary = {}
    for mname in a.models:
        bb = BACKBONES[mname](); md = out / mname; md.mkdir(exist_ok=True)
        feats, meta, bg_samp, bg_frame = [], [], [], []
        rng = np.random.default_rng(0); t0 = time.time()
        for n, (ci, clip, stem) in enumerate(frames):
            clip = Path(clip)
            labels = read_json(clip / "labels.json"); cats = labels["categories"]
            obj_cat = {int(o["id"]): o["category"] for o in labels["objects"]}
            rgb = cv2.imread(str(clip / "frames" / f"{stem}.jpg"))[..., ::-1].copy()
            ins = cv2.imread(str(clip / "masks" / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
            sem = cv2.imread(str(clip / "semantic" / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
            F = bb.dense(rgb, res[mname], a.shift); h, w = F.shape[:2]
            ids = [int(i) for i in np.unique(ins) if i and obj_cat.get(int(i)) in a.classes]
            area = lambda m: cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
            if ids:
                Wm = np.stack([area(ins == i) for i in ids])
                if a.min_purity > 0:                              # only patches mostly inside the mask
                    Wm = np.where(Wm >= a.min_purity, Wm, 0)
                ok = Wm.sum((1, 2)) >= a.min_patches
                if ok.any():
                    feats.append(l2n(mask_pool(F, Wm[ok])))
                    meta += [dict(cls=obj_cat[i], clip=ci, frame=stem, inst=i, px=int((ins == i).sum())) for i, o in zip(ids, ok) if o]
            bgw = area((ins == 0) & (sem == 0))                     # unlabelled and not an ignored category
            if bgw.sum() >= a.min_patches:
                bg_frame.append(dict(f=l2n(mask_pool(F, bgw[None]))[0], clip=ci, frame=stem))
                pure = np.flatnonzero(bgw.ravel() > 0.99)
                if len(pure):
                    sel = rng.choice(pure, min(len(pure), a.bg_per_frame), replace=False)
                    bg_samp.append(l2n(F.reshape(-1, F.shape[-1])[sel].cpu().numpy()))
            if n % 50 == 0 or n == len(frames) - 1:
                log(f"  {mname} {n + 1}/{len(frames)} grid {w}x{h}  [{time.time() - t0:.0f}s]")
        X = np.concatenate(feats); cls = np.array([m["cls"] for m in meta])
        anchors = l2n(np.stack([X[cls == c].mean(0) for c in a.classes]))
        bgS = np.concatenate(bg_samp); protos = spherical_kmeans(bgS, a.bg_protos)
        np.savez_compressed(md / "features.npz", X=X.astype(np.float16), cls=cls, clip=np.array([m["clip"] for m in meta]),
                            frame=np.array([m["frame"] for m in meta]), inst=np.array([m["inst"] for m in meta]),
                            px=np.array([m["px"] for m in meta]), bg=np.stack([b["f"] for b in bg_frame]).astype(np.float16),
                            bg_clip=np.array([b["clip"] for b in bg_frame]), clips=np.array(clip_names))
        np.savez(md / "anchors.npz", classes=np.array(a.classes), anchors=anchors.astype(np.float32), bg_protos=protos.astype(np.float32),
                 bg_anchor=l2n(bgS.mean(0)).astype(np.float32), res=res[mname], patch=bb.patch, model=mname, shift=a.shift)
        # separability: cosine to own anchor vs others, leave-one-out nearest-centroid accuracy (fg classes + background)
        st = dict(model=mname, res=res[mname], patch=bb.patch, shift=a.shift, min_purity=a.min_purity, n={c: int((cls == c).sum()) for c in a.classes},
                  n_background_frames=len(bg_frame), anchor_cosine={})
        for i, c in enumerate(a.classes):
            for j, d in enumerate(a.classes):
                if j > i:
                    st["anchor_cosine"][f"{c}-{d}"] = round(float(anchors[i] @ anchors[j]), 4)
            st["anchor_cosine"][f"{c}-background"] = round(float(anchors[i] @ l2n(bgS.mean(0))), 4)
        sums = {c: X[cls == c].sum(0) for c in a.classes}; cnt = {c: (cls == c).sum() for c in a.classes}
        correct = {c: 0 for c in a.classes}
        for k in range(len(X)):
            cents = l2n(np.stack([(sums[c] - (X[k] if cls[k] == c else 0)) / max(cnt[c] - (cls[k] == c), 1) for c in a.classes]))
            correct[cls[k]] += a.classes[int(np.argmax(cents @ X[k]))] == cls[k]
        st["loo_nearest_anchor_acc"] = {c: round(float(correct[c] / max(cnt[c], 1)), 4) for c in a.classes}
        st["mean_cos_to_own_anchor"] = {c: round(float((X[cls == c] @ anchors[i]).mean()), 4) for i, c in enumerate(a.classes)}
        write_json(md / "stats.json", st); summary[mname] = st
        log(f"  {mname}: {st['n']}, anchor cos {st['anchor_cosine']}, LOO acc {st['loo_nearest_anchor_acc']}")
        plot_embedding(md, mname, X, cls, np.array([m["clip"] for m in meta]), anchors, np.stack([b["f"] for b in bg_frame]),
                       np.array([b["clip"] for b in bg_frame]), a.classes, clip_names, a.perplexity)
        del bb
        import torch; torch.cuda.empty_cache()
    write_json(out / "summary.json", dict(clips=[os.path.abspath(c) for c in a.clip], classes=a.classes, models=summary))


def plot_embedding(md, mname, X, cls, clip, anchors, bg, bg_clip, classes, clip_names, perplexity):
    pts = np.concatenate([X, bg, anchors]); n_x, n_b = len(X), len(bg)
    labels = list(cls) + ["background"] * n_b + list(classes)
    clips = list(clip) + list(bg_clip) + [-1] * len(classes)
    cols = [CLASS_COLORS.get(l, (100, 100, 100)) for l in labels]
    mks = [MARKERS[c % len(MARKERS)] if c >= 0 else "star" for c in clips]
    szs = [3.5] * (n_x + n_b) + [11.0] * len(classes)
    proj, ev = pca2(np.concatenate([X, bg]))
    xy_pca = proj(pts)
    log(f"  {mname}: t-SNE on {len(pts)} points ...")
    xy_tsne = tsne(pts, perplexity=min(perplexity, (len(pts) - 1) / 3))
    legend = [(c, CLASS_COLORS.get(c, (100, 100, 100)), "rect") for c in list(classes) + ["background"]] + \
             [("star = anchor;", None, None)] + [(f"{MARKERS[i]} = {n}", None, None) for i, n in enumerate(clip_names)]
    title = f"{mname}: {', '.join(f'{c} {int((cls == c).sum())}' for c in classes)}, background {n_b} frames"
    pngs = []
    for name, xy, sub in (("pca", xy_pca, f"PCA (PC1 {ev[0]:.1%}, PC2 {ev[1]:.1%} of variance)"), ("tsne", xy_tsne, f"t-SNE (cosine, perplexity {perplexity:g})")):
        pngs.append(scatter(md / f"{name}.svg", [(sub, xy, cols, mks, szs)], title, legend))
    cv2.imwrite(str(md / "embedding.png"), np.concatenate(pngs, 1)[..., ::-1])
    np.savez(md / "embedding_2d.npz", pca=xy_pca, tsne=xy_tsne, labels=np.array(labels), clips=np.array(clips))


# --------------------------------------------------------------------------------------------------------------- eval
def guided_upsample(S, rgb, radius, eps, work=960):
    """Edge-aware upsampling of low-res maps S (K, h, w) to the guide image's resolution: He et al.'s colour guided filter
    (box filters + a per-pixel 3x3 solve), computed at a working width `work` and applied to the full-res guide
    ("fast guided filter"). radius in full-resolution pixels; eps on [0, 1] colour (larger = smoother, less edge snapping)."""
    import torch
    import torch.nn.functional as tf
    H, W = rgb.shape[:2]
    sc = min(1.0, work / W); Hs, Ws = max(1, round(H * sc)), max(1, round(W * sc)); r = max(1, round(radius * sc))
    Ifull = torch.from_numpy(rgb).cuda().permute(2, 0, 1).float() / 255
    I = tf.interpolate(Ifull[None], size=(Hs, Ws), mode="area")[0]
    p = tf.interpolate(torch.from_numpy(np.ascontiguousarray(S, np.float32)).cuda()[None], size=(Hs, Ws), mode="bilinear",
                       align_corners=False)[0]
    box = lambda x: tf.avg_pool2d(x[None], 2 * r + 1, 1, r, count_include_pad=False)[0]
    mI, mp = box(I), box(p)                                                        # (3, ..), (K, ..)
    cov_Ip = box((p[:, None] * I[None]).flatten(0, 1)).view(len(p), 3, Hs, Ws) - mp[:, None] * mI[None]
    var_I = box((I[:, None] * I[None]).flatten(0, 1)).view(3, 3, Hs, Ws) - mI[:, None] * mI[None]
    Sig = var_I.permute(2, 3, 0, 1) + eps * torch.eye(3, device="cuda")              # (Hs, Ws, 3, 3)
    a = torch.linalg.solve(Sig[None].expand(len(p), -1, -1, -1, -1), cov_Ip.permute(0, 2, 3, 1)[..., None])[..., 0]   # (K, Hs, Ws, 3)
    a = a.permute(0, 3, 1, 2)
    b = mp - (a * mI[None]).sum(1)
    ma = box(a.flatten(0, 1)).view_as(a); mb = box(b)
    ma = tf.interpolate(ma.flatten(0, 1)[None], size=(H, W), mode="bilinear", align_corners=False)[0].view(len(p), 3, H, W)
    mb = tf.interpolate(mb[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    return ((ma * Ifull[None]).sum(1) + mb).cpu().numpy()


def softmax_probs(S, temperature):
    """S (K, h, w) similarities [background, classes...] -> softmax probabilities."""
    z = S / temperature; z = z - z.max(0, keepdims=True); e = np.exp(z)
    return e / e.sum(0, keepdims=True)


def components(pred, probs, classes, k, min_area):
    """Instances for COCO AP: connected components of the argmax map, score = mean class probability inside."""
    from pycocotools import mask as mask_util
    dets = []
    for ci in range(len(classes)):
        m = (pred == ci + 1).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for j in range(1, n):
            if stats[j, cv2.CC_STAT_AREA] < min_area:
                continue
            cm = lab == j
            rle = mask_util.encode(np.asfortranarray(cm.astype(np.uint8))); rle["counts"] = rle["counts"].decode()
            dets.append(dict(image_id=k, category_id=ci + 1, score=round(float(probs[ci + 1][cm].mean()), 5), segmentation=rle))
    return dets


def heat_panel(path, img, probs, classes, label):
    """image | P(class) heatmaps (turbo), for a quick look at what the anchors respond to."""
    H, W = img.shape[:2]
    tiles = [img]
    for ci, c in enumerate(classes):
        hm = cv2.applyColorMap((np.clip(probs[ci + 1], 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
        t = (0.4 * img + 0.6 * hm).astype(np.uint8)
        cv2.putText(t, f"P({c})", (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
        tiles.append(t)
    p = np.concatenate(tiles, 1); s = 2400 / p.shape[1]
    p = np.ascontiguousarray(cv2.resize(p, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    cv2.putText(p, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), p[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])


def cmd_eval(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seg = Path(a.segeval); views = read_json(seg / "mapping.json")["views"]
    assert (seg / "gt").exists(), f"{seg}: run `python -m semlift.segeval ... --steps map render` first"
    summary = {}
    for mname in a.models:
        A = np.load(Path(a.anchors) / mname / "anchors.npz")
        classes = [str(c) for c in A["classes"]]
        assert classes == list(a.classes), f"anchors are for {classes}, --classes {a.classes}"
        res = int(A["res"]) if not a.res else parse_res(a.res, [mname])[mname]
        shift = a.shift if a.shift is not None else int(A["shift"]) if "shift" in A else 1
        tag = f"r{res}_s{shift}"
        bgk = A["bg_protos"] if a.background == "protos" else A["bg_anchor"][None]
        md = out / mname; md.mkdir(exist_ok=True)
        rd = out / f"{mname}{a.out_name}"; rd.mkdir(exist_ok=True)       # metrics / panels (sims cache stays in md)
        bb = None
        for kind in a.kinds:                                        # b) similarities at patch resolution, cached
            cache = md / f"sims_{kind}_{tag}.npz"
            if cache.exists() and "sims" not in a.redo:
                continue
            if bb is None:
                bb = BACKBONES[mname]()
            import torch
            anc = torch.from_numpy(np.concatenate([A["anchors"], bgk])).cuda()
            sims, t0 = {}, time.time()
            for k, r in enumerate(views):
                p = seg / "render" / f"{r['view']}.png" if kind == "render" else seg / "source" / f"{r['view']}.jpg"
                F = torch.nn.functional.normalize(bb.dense(cv2.imread(str(p))[..., ::-1].copy(), res, shift), dim=-1)
                s = (F @ anc.T).permute(2, 0, 1)                    # (C + K, h, w)
                bg = s[len(classes):].max(0, keepdim=True).values
                sims[r["view"]] = torch.cat([bg, s[:len(classes)]]).cpu().numpy().astype(np.float16)
                if k % 50 == 0 or k == len(views) - 1:
                    log(f"  {mname} {kind} {k + 1}/{len(views)}  [{time.time() - t0:.0f}s]")
            np.savez_compressed(cache, **sims)
        if bb is not None:
            del bb
            import torch; torch.cuda.empty_cache()
        ev = Evaluator(seg, a.clip, classes, a.panels, rd / "panels", borders=a.ignore_border)  # c) softmax -> metrics
        for kind in a.kinds:
            S = np.load(md / f"sims_{kind}_{tag}.npz")
            for k, r in enumerate(views):
                s = S[r["view"]].astype(np.float32)
                if a.upsample == "guided":
                    s_up = guided_upsample(s, ev.image(kind, k), -a.guide_radius * r["W"] / s.shape[2] if a.guide_radius < 0
                                           else a.guide_radius, a.guide_eps)
                else:
                    s_up = np.stack([cv2.resize(x, (r["W"], r["H"]), interpolation=cv2.INTER_LINEAR) for x in s])
                probs = softmax_probs(s_up, a.temperature)
                pred = probs.argmax(0)                                # 0 background, i + 1 = classes[i]
                dets = components(pred, probs, classes, k, a.min_area)
                ev.add(kind, k, probs[1:], pred, dets, label=f"{mname} anchors on {kind}")
                if k in ev.panel_ids:
                    heat_panel(rd / "panels" / f"heat_{kind}_{r['view']}.jpg", ev.image(kind, k), probs, classes,
                               f"{mname} on {kind} {r['view']} (T={a.temperature:g})")
        log(f"{mname}:")
        result = ev.write(rd, dict(model=mname, res=res, shift=shift, upsample=a.upsample, guide_radius=a.guide_radius,
                                   guide_eps=a.guide_eps, temperature=a.temperature, background=a.background,
                                   anchors=os.path.abspath(a.anchors), min_area=a.min_area))
        summary[f"{mname}{a.out_name}"] = {kind: {s: {k: v for k, v in r.items() if k != "per_class"} for s, r in rr.items()}
                          for kind, rr in result["kinds"].items()}
    write_json(out / f"summary{a.out_name}.json", dict(segeval=os.path.abspath(a.segeval), temperature=a.temperature, models=summary))
    log(f"-> {out}/summary.json, {out}/<model>/metrics.json, panels/")


# --------------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--models", nargs="+", default=list(BACKBONES), choices=list(BACKBONES))
    common.add_argument("--classes", nargs="+", default=["rock", "crater"])
    common.add_argument("--res", nargs="*", help="long side per model, e.g. dinov2=1036 siglip2=896 (defaults)")
    common.add_argument("--out", required=True)
    common.add_argument("--shift", type=int, default=None if "eval" in (argv or sys.argv) else 1,
                        help="sub-patch shift averaging: a shift x denser feature grid for shift^2 x the backbone cost "
                             "(eval: default = what the anchors used)")
    p = sub.add_parser("anchors", parents=[common], help="a) mask-averaged features, anchors, PCA / t-SNE")
    p.add_argument("--clip", nargs="+", required=True, help="labelled clip dir(s)")
    p.add_argument("--clip-names", nargs="*", help="legend names of the clips (default from the paths)")
    p.add_argument("--include-empty", action="store_true",
                   help="also use frames without annotations (fully labelled clips: they are pure background)")
    p.add_argument("--frame-stride", type=int, default=1, help="use every N-th labelled frame")
    p.add_argument("--exclude-segeval", nargs="*", help="segeval dirs whose mapped label frames are left out of the anchors")
    p.add_argument("--exclude-split", choices=["test", "all"], default="test", help="which of those views to exclude")
    p.add_argument("--min-patches", type=float, default=1.0, help="skip instances covering less than this many patches")
    p.add_argument("--bg-protos", type=int, default=8, help="background prototypes (spherical k-means)")
    p.add_argument("--bg-per-frame", type=int, default=200, help="unlabelled patches sampled per frame for the prototypes")
    p.add_argument("--perplexity", type=float, default=30)
    p.add_argument("--min-purity", type=float, default=0.0,
                   help="pool only patches at least this fraction inside the mask (0 = area-weighted over all touched patches)")
    p = sub.add_parser("eval", parents=[common], help="b, c) anchor similarity on renders -> softmax -> metrics")
    p.add_argument("--segeval", required=True, help="a semlift.segeval output dir (mapping.json, render/, source/, gt/)")
    p.add_argument("--clip", required=True, help="the label clip of that segeval run")
    p.add_argument("--anchors", required=True, help="output dir of `anchors`")
    p.add_argument("--kinds", nargs="+", default=["render", "source"], choices=["render", "source"])
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--background", choices=["protos", "mean"], default="protos",
                   help="background logit: max over the k-means prototypes, or the single mean background feature")
    p.add_argument("--upsample", choices=["guided", "bilinear"], default="guided",
                   help="patch similarities -> pixels: colour guided filter on the frame (edge-aware) or plain bilinear")
    p.add_argument("--guide-radius", type=float, default=16.0, help="guided filter radius in pixels; negative = that many feature cells (-1 = one cell)")
    p.add_argument("--guide-eps", type=float, default=1e-4, help="guided filter regulariser (larger = smoother)")
    p.add_argument("--out-name", default="", help="suffix of the per-model result dir (to compare settings side by side)")
    p.add_argument("--min-area", type=int, default=100, help="smallest connected component reported as an instance (px)")
    p.add_argument("--panels", type=int, default=12)
    p.add_argument("--ignore-border", type=int, nargs="*", default=[4], help="also write metrics_border<b>.json (label-edge band ignored)")
    p.add_argument("--redo", nargs="*", default=[], choices=["sims"])
    a = ap.parse_args(argv)
    {"anchors": cmd_anchors, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
