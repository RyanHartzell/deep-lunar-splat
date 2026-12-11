"""Render-vs-label segmentation evaluation of a plain (unhighlighted) trained splat.

Not a DVC stage: it runs in this repo's own env (`.venv`: gsplat, transformers SAM 3, pycocotools, pycolmap), not in the
mip-splatting / hloc envs, and needs nothing beyond what `uv sync --extra splat` installs. SAM 3 weights come from the local
Hugging Face cache (`--sam3`, default unsloth/sam3.1).

    python -m semlift.segeval --ply gopro_plain.ply --cameras data/work/gopro/mip/model/cameras.json \\
        --clip data/labels/gopro --out data/segeval/gopro [--undistort SFM_MODEL | --gt-dir data/work/gopro/scene]

Steps, each cached in --out (delete a file / dir, or pass --redo STEP, to recompute it):

1. map      training views (cameras.json of the 3DGS model, or the COLMAP model it was trained on) -> image name ->
            frame of the training clip -> source frame (video_idx / bag_idx / stamp) -> frame of the LABEL clip.
            --transform x' = s R x + t moves the cameras into the PLY's frame (e.g. align/transform.json for the
            mastcam splat aligned onto the GoPro one).                                     -> mapping.json
2. render   every mapped view with gsplat, mip-splatting's 3D filter folded into scales/opacities and its 2D filter
            as gsplat's antialiased mode (eps2d = --kernel-size), Gaussians nearer than 0.2 training units culled as in
            3DGS (see --train-transform, --sh-fix for splats exported to another frame). Also writes the labelled source frame and its GT
            in the training images' geometry (undistorted as the pipeline did).   -> render/, source/, gt/
3. segment  SAM 3 text prompts (--classes) on both the renders and the source frames (the source run is the control:
            it separates "the splat lost the object" from "the segmenter misses it anyway"). -> pred_<kind>.json
4. metrics  per class: IoU / Dice / precision / recall at --sem-thresh, pixel AP (threshold-free), instance AP / AP50 /
            AP75 (COCO, pycocotools); split by kind (render / source) x split (all / train / test).
                                                                                -> metrics.json, per_frame.csv, panels/
Conventions (match how semlift trained the splat):
* views are rendered with the principal point at the image centre, because 3DGS / mip-splatting ignore cx, cy (the
  splat was fitted to the undistorted images under that assumption); --principal-point colmap uses cx, cy instead;
* label semantic ids are categories index + 1 (rock 1, crater 2, unknown 3); unknown pixels are ignored and unknown
  instances are COCO crowd (ignore) regions;
* train / test: --llffhold N marks every N-th view (sorted names) as test, as 3DGS does with --eval (mastcam: 8).
"""
import argparse, csv, json, os, sys, time
from pathlib import Path
import cv2
import numpy as np

STEPS = ("map", "render", "segment", "metrics")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_json(p):
    with open(p) as f:
        return json.load(f)


def write_json(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{p}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, p)


# ---------------------------------------------------------------------------------------------------------------- map
def import_pycolmap():
    """pycolmap. The pycolmap-cuda12 wheel needs the pip CUDA 12 runtime preloaded (torch in this venv brings CUDA 13,
    under different sonames, and the loader does not search the nvidia/* wheel dirs)."""
    import ctypes, site
    os.environ.setdefault("GLOG_minloglevel", "1")
    try:
        import pycolmap
        return pycolmap
    except (ImportError, RuntimeError):
        pass
    for sp in site.getsitepackages():
        for lib in ("nvidia/cuda_runtime/lib/libcudart.so.12", "nvidia/curand/lib/libcurand.so.10"):
            if os.path.isfile(os.path.join(sp, lib)):
                ctypes.CDLL(os.path.join(sp, lib), mode=ctypes.RTLD_GLOBAL)
    import pycolmap
    return pycolmap


def load_cameras(path, principal_point="center"):
    """-> [{name, W, H, fx, fy, cx, cy, c2w (4x4)}] from a 3DGS cameras.json or a COLMAP model dir. Names without extension."""
    path = Path(path)
    views = []
    if path.suffix == ".json":
        for c in read_json(path):
            T = np.eye(4); T[:3, :3] = np.array(c["rotation"]); T[:3, 3] = c["position"]   # 3DGS: rotation = R_c2w, position = centre
            W, H = int(c["width"]), int(c["height"])
            views.append(dict(name=Path(c["img_name"]).stem, W=W, H=H, fx=float(c["fx"]), fy=float(c["fy"]),
                              cx=W / 2, cy=H / 2, c2w=T))
        if principal_point == "colmap":
            sys.exit("--principal-point colmap needs --cameras <COLMAP model dir> (cameras.json has no cx, cy)")
        return views
    pc = import_pycolmap()
    rec = pc.Reconstruction(str(path))
    for cam in rec.cameras.values():
        if cam.model.name not in ("PINHOLE", "SIMPLE_PINHOLE"):
            log(f"warning: COLMAP camera {cam.camera_id} is {cam.model.name}; views are rendered with its K only (no distortion). "
                "Use the undistorted model the splat was trained on (scene/sparse/0)")
    for im in rec.images.values():
        cam = rec.cameras[im.camera_id]
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        w2c = np.eye(4); w2c[:3] = cfw.matrix()
        K = cam.calibration_matrix()
        cx, cy = (K[0, 2], K[1, 2]) if principal_point == "colmap" else (cam.width / 2, cam.height / 2)
        views.append(dict(name=Path(im.name).stem, W=int(cam.width), H=int(cam.height), fx=float(K[0, 0]), fy=float(K[1, 1]),
                          cx=float(cx), cy=float(cy), c2w=np.linalg.inv(w2c)))
    return views


def apply_similarity(views, tf):
    """x' = s R x + t on the camera centres; orientations rotate by R. Intrinsics are unchanged (the scene scales with s)."""
    s, R, t = float(tf["s"]), np.array(tf["R"], float), np.array(tf["t"], float)
    assert abs(np.linalg.det(R) - 1) < 1e-4, "transform R is not a rotation"
    for v in views:
        T = v["c2w"].copy(); T[:3, :3] = R @ T[:3, :3]; T[:3, 3] = s * R @ T[:3, 3] + t; v["c2w"] = T
    return views


def clip_index(clip):
    """frame stem -> source key, and source key -> frame stem, for a labeler clip dir (frames/NNNNNN.jpg = clip_idx)."""
    meta = read_json(Path(clip) / "clip.json")
    by_idx = {int(f["clip_idx"]): f for f in meta["frames"]}
    stems = {}
    for p in sorted((Path(clip) / "frames").glob("*.jpg")):
        f = by_idx.get(int(p.stem)) if p.stem.isdigit() else None
        if f is None:
            continue
        key = ("video", int(f["video_idx"])) if f.get("video_idx") is not None else \
              ("bag", int(f["bag_idx"])) if f.get("bag_idx") is not None else ("stamp", int(f["stamp_ns"]))
        stems[p.stem] = key
    return stems, {k: s for s, k in stems.items()}, meta


def labelled_stems(clip, include_empty):
    """Frames of the label clip that count as labelled: >= 1 annotation (or every frame with --include-empty)."""
    clip = Path(clip)
    if include_empty:
        return {p.stem for p in (clip / "semantic").glob("*.png")}
    ann = read_json(clip / "annotations.json")
    has = {a["image_id"] for a in ann["annotations"]}
    return {Path(im["file_name"]).stem for im in ann["images"] if im["id"] in has}


def step_map(a, out):
    views = load_cameras(a.cameras, a.principal_point)
    if a.transform:
        views = apply_similarity(views, read_json(a.transform))
    views.sort(key=lambda v: v["name"])
    train_clip = a.train_clip or a.clip
    t_key, _, _ = clip_index(train_clip)
    _, l_stem, _ = clip_index(a.clip)
    labelled = labelled_stems(a.clip, a.include_empty)
    rows, miss = [], {"not_in_train_clip": 0, "no_label_frame": 0, "unlabelled": 0}
    for i, v in enumerate(views):
        key = t_key.get(v["name"])
        split = "test" if a.llffhold and i % a.llffhold == 0 else "train"
        if key is None:
            miss["not_in_train_clip"] += 1; continue
        ls = l_stem.get(key)
        if ls is None:
            miss["no_label_frame"] += 1; continue
        if ls not in labelled:
            miss["unlabelled"] += 1; continue
        rows.append(dict(view=v["name"], view_index=i, split=split, source=list(key), label_frame=ls,
                         W=v["W"], H=v["H"], fx=v["fx"], fy=v["fy"], cx=v["cx"], cy=v["cy"], c2w=v["c2w"].round(8).tolist()))
    meta = dict(ply=os.path.abspath(a.ply), cameras=os.path.abspath(a.cameras), transform=a.transform and os.path.abspath(a.transform),
                train_clip=os.path.abspath(train_clip), label_clip=os.path.abspath(a.clip), principal_point=a.principal_point,
                llffhold=a.llffhold, n_cameras=len(views), n_mapped=len(rows), skipped=miss)
    write_json(out / "mapping.json", dict(meta=meta, views=rows))
    log(f"map: {len(views)} training views -> {len(rows)} labelled frames ({miss}); "
        f"test views {sum(r['split'] == 'test' for r in rows)}")
    if not rows:
        sys.exit("no training view maps to a labelled frame: wrong --clip / --train-clip, or image names are not frame names")


# ----------------------------------------------------------------------------------------------------- GT geometry
class GtGeometry:
    """Brings label-clip frames / masks into the training images' geometry, the way semlift.prepare / build_scene did."""

    def __init__(self, a, W, H):
        self.gt_dir = Path(a.gt_dir) if a.gt_dir else None
        self.maps = None
        mode = a.undistort
        clip_meta = read_json(Path(a.clip) / "clip.json")
        if self.gt_dir:
            self.desc = f"pre-undistorted GT from {self.gt_dir}"; return
        if mode == "auto":
            mode = "known" if clip_meta.get("camera_info") else None
            if mode is None:
                sys.exit("the label clip has no camera_info (e.g. GoPro video): pass --undistort <COLMAP model with the "
                         "SfM-estimated OPENCV camera, i.e. data/work/<ds>/colmap/sfm>, --gt-dir <scene dir>, or --undistort none")
        if mode == "none":
            self.desc = "labels used as-is (no undistortion)"; return
        if mode == "known":       # semlift.prepare --camera known
            ci = clip_meta["camera_info"]
            K = np.array(ci["K"], float).reshape(3, 3); D = np.array(ci["D"], float); w, h = ci["width"], ci["height"]
            if int(clip_meta.get("image_rotation_deg", 0)) == 180:
                K[0, 2] = w - 1 - K[0, 2]; K[1, 2] = h - 1 - K[1, 2]; D[2] *= -1; D[3] *= -1
            self.desc = "undistorted from clip.json camera_info (semlift.prepare --camera known)"
        else:                     # semlift.build_scene --camera self: OPENCV camera of the SfM model
            rec = import_pycolmap().Reconstruction(str(mode))
            cam = next(iter(rec.cameras.values()))
            assert cam.model.name == "OPENCV", f"expected the OPENCV SfM camera, got {cam.model.name} (pass colmap/sfm, not scene/sparse/0)"
            fx, fy, cx, cy, k1, k2, p1, p2 = cam.params; w, h = cam.width, cam.height
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]); D = np.array([k1, k2, p1, p2])
            self.desc = f"undistorted with the SfM OPENCV camera of {mode} (semlift.build_scene --camera self)"
        Kn, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0, (w, h))
        self.maps = cv2.initUndistortRectifyMap(K, D, None, Kn, (w, h), cv2.CV_32FC1)
        self.Kn = Kn
        if (w, h) != (W, H):
            log(f"warning: label frames are {w}x{h}, training views {W}x{H}; GT is resized (nearest)")

    def load(self, clip, view_name, label_frame, W, H):
        """-> (rgb uint8 HxWx3, semantic uint16 HxW, instance uint16 HxW) in the training geometry at W x H."""
        if self.gt_dir:
            base, name = self.gt_dir, view_name
            img = cv2.imread(str(base / "images" / f"{name}.jpg"))
        else:
            base, name = Path(clip), label_frame
            img = cv2.imread(str(base / "frames" / f"{name}.jpg"))
        sem = cv2.imread(str(base / "semantic" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        ins = cv2.imread(str(base / "masks" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        assert img is not None and sem is not None and ins is not None, f"missing frame / semantic / masks for {name} in {base}"
        if self.maps is not None:
            m1, m2 = self.maps
            img = cv2.remap(img, m1, m2, cv2.INTER_LINEAR)
            sem = cv2.remap(sem, m1, m2, cv2.INTER_NEAREST); ins = cv2.remap(ins, m1, m2, cv2.INTER_NEAREST)
        if img.shape[:2] != (H, W):
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            sem = cv2.resize(sem, (W, H), interpolation=cv2.INTER_NEAREST); ins = cv2.resize(ins, (W, H), interpolation=cv2.INTER_NEAREST)
        return img[..., ::-1].copy(), sem, ins


# ------------------------------------------------------------------------------------------------------------- render
def load_ply_gaussians(ply, device):
    """3DGS / mip-splatting PLY -> gsplat tensors. mip-splatting's 3D filter (filter_3D) is folded into scales and
    opacities exactly as its get_scaling_with_3D_filter / get_opacity_with_3D_filter do."""
    import torch
    from plyfile import PlyData
    v = PlyData.read(ply)["vertex"].data
    f = lambda *k: np.stack([np.asarray(v[x], np.float32) for x in k], 1)
    means = f("x", "y", "z")
    scales = np.exp(f("scale_0", "scale_1", "scale_2"))
    quats = f("rot_0", "rot_1", "rot_2", "rot_3")                                 # w x y z, as gsplat expects
    opac = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float32)))
    rest = sorted((n for n in v.dtype.names if n.startswith("f_rest_")), key=lambda n: int(n.split("_")[-1]))
    n_coef = len(rest) // 3 + 1
    deg = int(round(np.sqrt(n_coef))) - 1
    assert (deg + 1) ** 2 == n_coef, f"{len(rest)} f_rest_* columns is not an SH degree"
    sh = np.concatenate([f("f_dc_0", "f_dc_1", "f_dc_2")[:, None], f(*rest).reshape(len(v), 3, n_coef - 1).transpose(0, 2, 1)], 1)
    filt = "filter_3D" in v.dtype.names
    if filt:
        f3 = np.asarray(v["filter_3D"], np.float32)[:, None]
        s2 = scales ** 2; s2f = s2 + f3 ** 2
        opac = opac * np.sqrt(np.prod(s2, 1) / np.prod(s2f, 1))
        scales = np.sqrt(s2f)
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)
    return dict(means=T(means), scales=T(scales), quats=T(quats / np.linalg.norm(quats, axis=1, keepdims=True)),
                opacities=T(opac), colors=T(sh), sh_degree=deg, n=len(v), filter_3D=filt)


def step_render(a, out):
    import torch
    from gsplat import rasterization
    M = read_json(out / "mapping.json")
    views = M["views"]
    for d in ("render", "source", "gt"):
        (out / d).mkdir(exist_ok=True)
    todo = [r for r in views if not (out / "render" / f"{r['view']}.png").exists() or not (out / "gt" / f"{r['view']}_sem.png").exists()]
    if not todo:
        log("render: cached"); return
    g = GtGeometry(a, views[0]["W"], views[0]["H"])
    log(f"render: {len(todo)} views; GT: {g.desc}")
    G = load_ply_gaussians(a.ply, "cuda")
    tt = read_json(a.train_transform) if a.train_transform else None
    near = a.near_plane if a.near_plane is not None else 0.2 * (float(tt["s"]) if tt else 1.0)
    Q = None
    if a.sh_fix == "inverse-rotation":
        if tt is None:
            sys.exit("--sh-fix inverse-rotation needs --train-transform")
        from gsplat.cuda._wrapper import spherical_harmonics
        R = torch.tensor(tt["R"], dtype=torch.float32, device="cuda"); Q = R @ R          # row vectors: d @ (R R) = R^T R^T d
    eps2d, rmode = (a.kernel_size, "antialiased") if a.kernel_size > 0 else (0.3, "classic")
    log(f"  {G['n']:,} Gaussians, SH degree {G['sh_degree']}, mip 3D filter {'folded in' if G['filter_3D'] else 'absent'}, "
        f"{rmode} rasterizer eps2d {eps2d}, near plane {near:.3f}, SH fix {a.sh_fix}")
    psnr_rows = []
    t0 = time.time()
    for k, r in enumerate(todo):
        K = torch.tensor([[r["fx"], 0, r["cx"]], [0, r["fy"], r["cy"]], [0, 0, 1]], dtype=torch.float32, device="cuda")[None]
        vm = torch.linalg.inv(torch.tensor(r["c2w"], dtype=torch.float64)).float().cuda()[None]
        with torch.no_grad():
            colors, deg = G["colors"], G["sh_degree"]
            if Q is not None:                                                # evaluate SH ourselves with corrected directions
                C = torch.tensor(r["c2w"], dtype=torch.float32, device="cuda")[:3, 3]
                d = G["means"] - C; d = d / d.norm(dim=1, keepdim=True)
                colors, deg = (spherical_harmonics(G["sh_degree"], d @ Q, G["colors"]) + 0.5).clamp_min(0), None
            img, alpha, _ = rasterization(G["means"], G["quats"], G["scales"], G["opacities"], colors, vm, K, r["W"], r["H"],
                                          sh_degree=deg, near_plane=near, far_plane=1e10, eps2d=eps2d, rasterize_mode=rmode)
        img = img + (1 - alpha) * a.background                               # composite over the background
        rgb = (img[0].clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
        cv2.imwrite(str(out / "render" / f"{r['view']}.png"), rgb[..., ::-1])
        src, sem, ins = g.load(a.clip, r["view"], r["label_frame"], r["W"], r["H"])
        cv2.imwrite(str(out / "source" / f"{r['view']}.jpg"), src[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(out / "gt" / f"{r['view']}_sem.png"), sem); cv2.imwrite(str(out / "gt" / f"{r['view']}_ins.png"), ins)
        psnr = -10 * np.log10(np.mean((rgb.astype(np.float32) - src) ** 2) / 255 ** 2 + 1e-12)
        psnr_rows.append(dict(view=r["view"], split=r["split"], psnr=round(float(psnr), 3)))
        if k % 20 == 0 or k == len(todo) - 1:
            log(f"  {k + 1}/{len(todo)} {r['view']} ({r['split']}) PSNR vs source {psnr:.1f} dB  [{time.time() - t0:.0f}s]")
    del G; torch.cuda.empty_cache()
    with open(out / "psnr.csv", "w", newline="") as fh:            # sanity check: a wrongly posed / coloured render shows here first
        w = csv.DictWriter(fh, fieldnames=["view", "split", "psnr"]); w.writeheader(); w.writerows(psnr_rows)
    for sp in ("train", "test"):
        v = [x["psnr"] for x in psnr_rows if x["split"] == sp]
        if v:
            log(f"  mean PSNR {sp}: {np.mean(v):.2f} dB over {len(v)} views")


# ------------------------------------------------------------------------------------------------------------ segment
class Sam3Segmenter:
    def __init__(self, name, device="cuda"):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch = torch
        self.proc = Sam3Processor.from_pretrained(name)
        self.model = Sam3Model.from_pretrained(name, torch_dtype=torch.bfloat16).to(device).eval()
        self.device = device
        self.text = {}

    def __call__(self, rgb, prompts, min_score, max_dets):
        """rgb HxWx3 uint8 -> {prompt: (scores[n], masks bool[n, H, W])}; one image encoding shared by all prompts."""
        torch = self.torch
        H, W = rgb.shape[:2]
        x = self.proc(images=rgb, return_tensors="pt")
        out = {}
        with torch.no_grad():
            vis = self.model.get_vision_features(pixel_values=x["pixel_values"].to(self.device, torch.bfloat16))
            for p in prompts:
                if p not in self.text:
                    self.text[p] = {k: v.to(self.device) for k, v in self.proc(text=p, return_tensors="pt").items()}
                o = self.model(vision_embeds=vis, **self.text[p])
                sc = o.pred_logits[0].float().sigmoid()
                if o.presence_logits is not None:
                    sc = sc * o.presence_logits[0].float().sigmoid()
                keep = torch.nonzero(sc >= min_score).flatten()
                keep = keep[sc[keep].argsort(descending=True)][:max_dets]
                masks = []
                for c in (keep.split(16) if len(keep) else ()):
                    m = torch.nn.functional.interpolate(o.pred_masks[0, c][None].float(), size=(H, W), mode="bilinear", align_corners=False)[0]
                    masks.append((m > 0).cpu().numpy())            # logit > 0 == sigmoid > 0.5 (processor default)
                out[p] = (sc[keep].cpu().numpy(), np.concatenate(masks) if masks else np.zeros((0, H, W), bool))
        return out


def step_segment(a, out, kinds):
    from pycocotools import mask as mask_util
    views = read_json(out / "mapping.json")["views"]
    todo = [k for k in kinds if not (out / f"pred_{k}.json").exists()]
    if not todo:
        log("segment: cached"); return
    log(f"segment: SAM 3 ({a.sam3}) prompts {a.classes} on {len(views)} x {todo}")
    seg = Sam3Segmenter(a.sam3)
    for kind in todo:
        preds, t0 = [], time.time()
        for k, r in enumerate(views):
            p = out / ("render" if kind == "render" else "source") / (f"{r['view']}.png" if kind == "render" else f"{r['view']}.jpg")
            rgb = cv2.imread(str(p))[..., ::-1].copy()
            res = seg(rgb, a.classes, a.min_score, a.max_dets)
            for ci, c in enumerate(a.classes):
                for s, m in zip(*res[c]):
                    rle = mask_util.encode(np.asfortranarray(m.astype(np.uint8))); rle["counts"] = rle["counts"].decode()
                    preds.append(dict(image_id=k, category_id=ci + 1, score=round(float(s), 5), segmentation=rle))
            if k % 25 == 0 or k == len(views) - 1:
                log(f"  {kind} {k + 1}/{len(views)}  [{time.time() - t0:.0f}s]")
        write_json(out / f"pred_{kind}.json", preds)
    del seg
    import torch; torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------------------ metrics
N_BINS = 1000


def pixel_ap(pos_hist, neg_hist):
    """AP from score histograms (bin b = scores in [b/N, (b+1)/N)); pixels never covered by a prediction sit in bin 0."""
    tp = np.cumsum(pos_hist[::-1]); fp = np.cumsum(neg_hist[::-1])
    P = pos_hist.sum()
    if P == 0:
        return None
    rec = tp / P; prec = tp / np.maximum(tp + fp, 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]                        # interpolated (monotone) precision
    return float(np.sum(np.diff(np.concatenate([[0], rec])) * prec))


def coco_eval(gt_imgs, gt_anns, dets, classes, img_ids):
    import contextlib, io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if not img_ids:
        return {}
    gt = COCO()
    gt.dataset = dict(images=[i for i in gt_imgs if i["id"] in img_ids], annotations=[dict(x) for x in gt_anns if x["image_id"] in img_ids],
                      categories=[dict(id=i + 1, name=c) for i, c in enumerate(classes)])
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        d = [dict(x) for x in dets if x["image_id"] in img_ids]           # loadRes / COCOeval add keys to these dicts
        dt = gt.loadRes(d) if d else None
    res = {}
    for ci, c in enumerate(classes):
        if not any(x["category_id"] == ci + 1 and not x["iscrowd"] for x in gt.dataset["annotations"]):
            res[c] = None                                   # no GT instance of this class in these views: AP undefined
            continue
        if dt is None or not any(x["category_id"] == ci + 1 for x in dt.dataset["annotations"]):
            res[c] = dict(AP=0.0, AP50=0.0, AP75=0.0, AR100=0.0); continue
        E = COCOeval(gt, dt, "segm"); E.params.imgIds = sorted(img_ids); E.params.catIds = [ci + 1]
        with contextlib.redirect_stdout(io.StringIO()):
            E.evaluate(); E.accumulate(); E.summarize()
        st = E.stats
        res[c] = dict(AP=round(float(st[0]), 4), AP50=round(float(st[1]), 4), AP75=round(float(st[2]), 4), AR100=round(float(st[8]), 4))
    return res


class Evaluator:
    """Segmentation metrics against the label GT that `render` wrote to <segeval dir>/gt (training-view geometry).

    add(kind, k, score, pred, dets) per view: score (C, H, W) per-class scores in [0, 1] (pixel AP), pred (H, W) int
    semantic prediction (0 background, i + 1 = classes[i]; IoU / Dice / precision / recall), dets COCO results for view k
    (instance AP). result() -> {kind: {split: metrics}}; rows = per-frame CSV rows."""

    def __init__(self, segeval_dir, clip, classes, panels=0, panel_dir=None, borders=(0,)):
        """borders: also score with pixels within b px of a GT label edge ignored (b = 0 is the main result, metrics.json;
        b > 0 -> metrics_border<b>.json, the protocol of the colleague's lifted-label scores uses 4). Instance AP is not
        affected by the band."""
        from pycocotools import mask as mask_util
        self.borders = sorted(set(borders) | {0})
        self.dir = Path(segeval_dir)
        M = read_json(self.dir / "mapping.json"); self.meta = M["meta"]; self.views = views = M["views"]
        labels = read_json(Path(clip) / "labels.json")
        cats = labels.get("categories") or [c["name"] for c in read_json(Path(clip) / "annotations.json")["categories"]]
        missing = [c for c in classes if c not in cats]
        assert not missing, f"classes {missing} are not label categories {cats}"
        self.C = C = list(classes)
        self.sem_id = {c: cats.index(c) + 1 for c in C}
        self.ignore_ids = [i + 1 for i, c in enumerate(cats) if c not in C]           # e.g. unknown
        obj_cat = {int(o["id"]): o["category"] for o in labels["objects"]}
        self.gt_imgs, self.gt_anns = [], []
        for k, r in enumerate(views):
            ins = cv2.imread(str(self.dir / "gt" / f"{r['view']}_ins.png"), cv2.IMREAD_UNCHANGED)
            self.gt_imgs.append(dict(id=k, width=r["W"], height=r["H"]))
            for i in np.unique(ins):
                if i == 0:
                    continue
                c = obj_cat.get(int(i))
                rle = mask_util.encode(np.asfortranarray((ins == i).astype(np.uint8)))
                area = float(mask_util.area(rle)); bbox = mask_util.toBbox(rle).tolist()
                targets = [C.index(c)] if c in C else (range(len(C)) if c is not None else [])
                for ci in targets:          # unknown-category instances: crowd (ignore) region in every class
                    self.gt_anns.append(dict(id=len(self.gt_anns) + 1, image_id=k, category_id=ci + 1, segmentation=rle, area=area,
                                             bbox=bbox, iscrowd=int(c not in C)))
        self.splits = {"all": list(range(len(views)))}
        if any(r["split"] == "test" for r in views):
            self.splits["train"] = [k for k, r in enumerate(views) if r["split"] == "train"]
            self.splits["test"] = [k for k, r in enumerate(views) if r["split"] == "test"]
        self.panel_dir = Path(panel_dir) if panel_dir else None
        self.panel_ids = set(np.linspace(0, len(views) - 1, min(panels, len(views))).round().astype(int).tolist()) if panels else set()
        self.acc, self.dets, self.rows = {b: {} for b in self.borders}, {}, []

    @staticmethod
    def edge_band(sem, b):
        """pixels within b px of a boundary between different semantic ids."""
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * b + 1, 2 * b + 1))
        s = sem.astype(np.uint16)
        return cv2.dilate(s, k) != cv2.erode(s, k)

    def gt(self, k):
        """-> (gtc (H, W) int: 0 background, i + 1 = classes[i]; valid (H, W) bool: not an ignored category)."""
        sem = cv2.imread(str(self.dir / "gt" / f"{self.views[k]['view']}_sem.png"), cv2.IMREAD_UNCHANGED)
        gtc = np.zeros(sem.shape, np.int64)
        for ci, c in enumerate(self.C):
            gtc[sem == self.sem_id[c]] = ci + 1
        return gtc, ~np.isin(sem, self.ignore_ids)

    def image(self, kind, k):
        r = self.views[k]
        p = self.dir / "source" / f"{r['view']}.jpg" if kind == "source" else self.dir / "render" / f"{r['view']}.png"
        return cv2.imread(str(p))[..., ::-1].copy()

    def add(self, kind, k, score, pred, dets, label=None):
        C, r = self.C, self.views[k]
        gtc, valid0 = self.gt(k)
        self.dets.setdefault(kind, []).extend(dets)
        row = dict(view=r["view"], label_frame=r["label_frame"], split=r["split"], kind=kind)
        in_split = [s for s, ids in self.splits.items() if k in ids]
        for b in self.borders:
            valid = valid0 & ~self.edge_band(gtc, b) if b else valid0
            self._accumulate(b, kind, score, pred, gtc, valid, in_split, row if b == 0 else {})
        self.rows.append(row)
        if k in self.panel_ids and self.panel_dir:
            self.panel_dir.mkdir(parents=True, exist_ok=True)
            write_panel(self.panel_dir / f"{kind}_{r['view']}.jpg", self.image("source", k), self.image("render", k), kind, gtc, pred,
                        valid0, label or "prediction")

    def _accumulate(self, b, kind, score, pred, gtc, valid, in_split, row):
        C = self.C
        acc = self.acc[b].setdefault(kind, {s: dict(tp=np.zeros(len(C)), fp=np.zeros(len(C)), fn=np.zeros(len(C)), bg=np.zeros(3),
                                                    pos=np.zeros((len(C), N_BINS)), neg=np.zeros((len(C), N_BINS))) for s in self.splits})
        for ci, c in enumerate(C):
            g = (gtc == ci + 1) & valid; p = (pred == ci + 1) & valid
            tp, fp, fn = (g & p).sum(), (~g & p).sum(), (g & ~p).sum()
            row[f"{c}_gt_px"] = int(g.sum()); row[f"{c}_iou"] = round(tp / (tp + fp + fn), 4) if tp + fp + fn else ""
            row[f"{c}_dice"] = round(2 * tp / (2 * tp + fp + fn), 4) if tp + fp + fn else ""
            b = np.minimum((np.clip(score[ci][valid], 0, 1) * N_BINS).astype(np.int64), N_BINS - 1)
            gv = g[valid]
            ph = np.bincount(b[gv], minlength=N_BINS); nh = np.bincount(b[~gv], minlength=N_BINS)
            for s in in_split:
                A = acc[s]; A["tp"][ci] += tp; A["fp"][ci] += fp; A["fn"][ci] += fn; A["pos"][ci] += ph; A["neg"][ci] += nh
        gb, pb = (gtc == 0) & valid, (pred == 0) & valid
        for s in in_split:
            acc[s]["bg"] += ((gb & pb).sum(), (~gb & pb).sum(), (gb & ~pb).sum())

    def result(self, border=0):
        C, out = self.C, {}
        for kind, acc in self.acc[border].items():
            res = {}
            for s, ids in self.splits.items():
                A = acc[s]; per = {}
                for ci, c in enumerate(C):
                    tp, fp, fn = A["tp"][ci], A["fp"][ci], A["fn"][ci]
                    ap = pixel_ap(A["pos"][ci], A["neg"][ci])
                    per[c] = dict(IoU=round(tp / max(tp + fp + fn, 1), 4), Dice=round(2 * tp / max(2 * tp + fp + fn, 1), 4),
                                  precision=round(tp / max(tp + fp, 1), 4), recall=round(tp / max(tp + fn, 1), 4),
                                  pixel_AP=None if ap is None else round(ap, 4), gt_pixels=int(tp + fn))
                tp, fp, fn = A["bg"]
                bg_iou = tp / max(tp + fp + fn, 1)
                inst = coco_eval(self.gt_imgs, self.gt_anns, self.dets.get(kind, []), C, set(ids))
                for c in C:
                    per[c]["instance"] = inst.get(c)
                mean = lambda key: round(float(np.mean([per[c][key] for c in C if per[c][key] is not None])), 4)
                ap_inst = [per[c]["instance"]["AP"] for c in C if per[c]["instance"] and per[c]["instance"]["AP"] >= 0]
                ap50 = [per[c]["instance"]["AP50"] for c in C if per[c]["instance"] and per[c]["instance"]["AP50"] >= 0]
                res[s] = dict(n_views=len(ids), mIoU=mean("IoU"),
                              mIoU_with_background=round(float(np.mean([per[c]["IoU"] for c in C] + [bg_iou])), 4),
                              mDice=mean("Dice"), pixel_mAP=mean("pixel_AP"),
                              instance_mAP=round(float(np.mean(ap_inst)), 4) if ap_inst else None,
                              instance_mAP50=round(float(np.mean(ap50)), 4) if ap50 else None,
                              background_IoU=round(float(bg_iou), 4), per_class=per)
            out[kind] = res
        return out

    def write(self, out_dir, extra_meta=None, name="metrics.json", csv_name="per_frame.csv"):
        meta = dict(**self.meta, classes=self.C, n_views=len(self.views), splits={s: len(v) for s, v in self.splits.items()},
                    **(extra_meta or {}))
        for b in self.borders[1:]:
            stem, ext = os.path.splitext(name)
            write_json(Path(out_dir) / f"{stem}_border{b}{ext}", dict(meta=dict(meta, ignore_border_px=b), kinds=self.result(b)))
        result = dict(meta=meta, kinds=self.result())
        write_json(Path(out_dir) / name, result)
        with open(Path(out_dir) / csv_name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0].keys())); w.writeheader(); w.writerows(self.rows)
        print_table(result, self.C)
        return result


def step_metrics(a, out, kinds):
    from pycocotools import mask as mask_util
    ev = Evaluator(out, a.clip, a.classes, a.panels, out / "panels", borders=a.ignore_border)
    for kind in kinds:
        by_img = {}
        for d in read_json(out / f"pred_{kind}.json"):
            by_img.setdefault(d["image_id"], []).append(d)
        for k, r in enumerate(ev.views):
            score = np.zeros((len(ev.C), r["H"], r["W"]), np.float32)
            for d in by_img.get(k, []):
                m = mask_util.decode(d["segmentation"]).astype(bool)
                sc = score[d["category_id"] - 1]; np.maximum(sc, np.where(m, d["score"], 0), out=sc)
            pred = np.where(score.max(0) >= a.sem_thresh, score.argmax(0) + 1, 0)        # 0 bg, i + 1 = class C[i]
            ev.add(kind, k, score, pred, by_img.get(k, []), label=f"SAM 3 on {kind}")
    ev.write(out, dict(sem_thresh=a.sem_thresh, min_score=a.min_score, sam3=a.sam3))


PAL = np.array([[0, 0, 0], [255, 80, 40], [40, 160, 255]], np.uint8)       # bg, class 1, class 2 (RGB)


def write_panel(path, src, ren, kind, gtc, pred, valid, label="prediction"):
    """source | render / GT | prediction (on the image the prediction came from); grey = ignored pixels."""
    base = src if kind == "source" else ren
    n = int(max(gtc.max(), pred.max())) + 1
    pal = PAL if len(PAL) >= n else np.concatenate([PAL, np.random.default_rng(0).integers(0, 255, (n, 3), dtype=np.uint8)])

    def over(img, lab):
        o = img.copy(); m = lab > 0
        o[m] = (0.45 * img[m] + 0.55 * pal[lab[m]]).astype(np.uint8); o[~valid] = (0.3 * img[~valid] + 90).astype(np.uint8)
        return o
    p = np.concatenate([np.concatenate([src, ren], 1), np.concatenate([over(base, gtc), over(base, pred)], 1)], 0)
    s = 1600 / p.shape[1]
    p = np.ascontiguousarray(cv2.resize(p, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    for txt, (x, y) in (("source", (8, 24)), ("render", (808, 24)), (f"GT on {kind}", (8, p.shape[0] // 2 + 24)),
                        (label, (808, p.shape[0] // 2 + 24))):
        cv2.putText(p, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), p[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])


def print_table(result, C):
    f = lambda v: "  –  " if v is None else f"{v:.3f}"
    print(f"\n{'kind':8s} {'split':6s} {'n':>4s} {'mIoU':>6s} {'mDice':>6s} {'pxmAP':>6s} {'mAP':>6s} {'mAP50':>6s}   "
          + "   ".join(f"{c}: IoU / Dice / pxAP / AP" for c in C))
    for kind, res in result["kinds"].items():
        for s, r in res.items():
            pc = "   ".join(f"{f(r['per_class'][c]['IoU'])} / {f(r['per_class'][c]['Dice'])} / {f(r['per_class'][c]['pixel_AP'])} / "
                            f"{f((r['per_class'][c]['instance'] or {}).get('AP'))}" for c in C)
            print(f"{kind:8s} {s:6s} {r['n_views']:4d} {f(r['mIoU']):>6s} {f(r['mDice']):>6s} {f(r['pixel_mAP']):>6s} "
                  f"{f(r['instance_mAP']):>6s} {f(r['instance_mAP50']):>6s}   {pc}")


# --------------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True, help="plain (unhighlighted) 3DGS / mip-splatting PLY")
    ap.add_argument("--cameras", required=True, help="the model's cameras.json, or the COLMAP model it was trained on (scene/sparse/0)")
    ap.add_argument("--clip", required=True, help="labeler clip dir with the labels (frames/, semantic/, masks/, labels.json)")
    ap.add_argument("--out", required=True)
    g = ap.add_argument_group("mapping")
    g.add_argument("--train-clip", help="clip the splat was trained on, if not --clip (frames matched by video_idx / bag_idx / stamp)")
    g.add_argument("--transform", help="similarity JSON {s, R, t}: x_ply = s R x_cameras + t (e.g. align/transform.json)")
    g.add_argument("--llffhold", type=int, default=0, help="every N-th view (sorted) is a held-out test view (3DGS --eval: 8)")
    g.add_argument("--include-empty", action="store_true", help="also evaluate label frames without any annotation")
    g.add_argument("--principal-point", choices=["center", "colmap"], default="center")
    g = ap.add_argument_group("GT geometry (labels -> training images)")
    g.add_argument("--undistort", default="auto", help="auto (clip camera_info), known, none, or a COLMAP model dir with the SfM "
                                                       "OPENCV camera (colmap/sfm) for --camera self datasets")
    g.add_argument("--gt-dir", help="already-undistorted scene dir with images/, semantic/, masks/ named like the training views")
    g = ap.add_argument_group("render")
    g.add_argument("--kernel-size", type=float, default=0.1, help="mip-splatting 2D filter (its --kernel_size); 0 = classic 3DGS "
                   "(e.g. SparseGS): 0.3 px dilation, no opacity compensation")
    g.add_argument("--train-transform", help="similarity JSON {s, R, t} from the frame the splat was TRAINED in to the PLY / camera "
                   "frame, for splats exported to another frame (e.g. transforms/gopro_to_world.json). Sets the 3DGS near-plane "
                   "cull (0.2 training units = 0.2 s) and is needed by --sh-fix")
    g.add_argument("--near-plane", type=float, help="near-plane cull in PLY units (default 0.2 training units, as 3DGS / "
                   "mip-splatting cull Gaussians closer than 0.2; 0.2 s with --train-transform)")
    g.add_argument("--sh-fix", choices=["none", "inverse-rotation"], default="none",
                   help="inverse-rotation: the export rotated the SH coefficients by R^T instead of R (aligned_semantic_splats "
                        "bundle, 2026-12); colours are then evaluated at view directions R^T R^T d. Needs --train-transform")
    g.add_argument("--background", type=float, default=0.0, help="background grey level (3DGS default black)")
    g = ap.add_argument_group("segment / metrics")
    g.add_argument("--classes", nargs="+", default=["rock", "crater"], help="label categories, also used as SAM 3 text prompts")
    g.add_argument("--sam3", default="unsloth/sam3.1")
    g.add_argument("--min-score", type=float, default=0.05, help="keep detections down to this score (for AP)")
    g.add_argument("--max-dets", type=int, default=100)
    g.add_argument("--sem-thresh", type=float, default=0.3, help="score threshold for the semantic map (IoU / Dice)")
    g.add_argument("--kinds", nargs="+", default=["render", "source"], choices=["render", "source"])
    g.add_argument("--panels", type=int, default=12, help="number of evenly spaced views to draw comparison panels for")
    g.add_argument("--ignore-border", type=int, nargs="*", default=[4], help="also write metrics_border<b>.json with pixels "
                   "within b px of a label edge ignored (the lifted-label protocol uses 4)")
    ap.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS)
    ap.add_argument("--redo", nargs="*", default=[], choices=STEPS, help="recompute these steps even if cached")
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if "map" in a.redo or "render" in a.redo:
        for d in ("render", "source", "gt"):
            for p in (out / d).glob("*") if (out / d).exists() else []:
                p.unlink()
    if a.redo:
        for k in a.kinds if {"map", "render", "segment"} & set(a.redo) else []:
            (out / f"pred_{k}.json").unlink(missing_ok=True)
    if "map" in a.steps and ("map" in a.redo or not (out / "mapping.json").exists()):
        step_map(a, out)
    elif "map" in a.steps:
        log("map: cached (mapping.json)")
    if "render" in a.steps:
        step_render(a, out)
    if "segment" in a.steps:
        step_segment(a, out, a.kinds)
    if "metrics" in a.steps:
        step_metrics(a, out, a.kinds)
        log(f"-> {out}/metrics.json, per_frame.csv, panels/")


if __name__ == "__main__":
    main()
