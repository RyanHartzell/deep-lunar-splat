"""Scores the 3D-lifted labels of a splat (rendered from the Gaussians) with segeval's Evaluator, next to SAM 3 and the
feature probes on the same views. Not a DVC stage; runs in .venv.

    python -m semlift.lifteval --segeval data/segeval/gopro_mip --clip <label clip> \\
        --plain splats/plain/gopro_mip_plain_world.ply \\
        --highlighted splats/highlighted/mip/gopro_query_rock_world.ply splats/highlighted/mip/gopro_query_crater_world.ply \\
        --train-transform transforms/gopro_to_world.json [--kernel-size 0 for SparseGS]

Labels are recovered from the highlighted copies, which hold the same Gaussians in the same order as the plain PLY and
differ only in colour: background Gaussians are dimmed (DC colour = 0.7 c), labelled Gaussians of the queried class are
tinted 0.35 c + 0.65 c_i with a fixed colour c_i per instance. So a Gaussian whose DC colour is not 0.7 c is labelled, its
class is the queried class of that file, and its instance is the cluster of (h - 0.35 c) / 0.65.

Rendering follows the colleague's lifted-label protocol (--rule argmax-bg reproduces their GoPro mip-splatting test IoU,
0.818 / 0.496 vs 0.82 / 0.50, with --ignore-border 4): every Gaussian carries a one-hot instance colour and the plain
model's geometry / opacity; unlabelled Gaussians vote for background; pixels with accumulated opacity below
--opacity-thresh (0.3) are background, otherwise the strongest of background / rock / crater wins. Pixel-AP score = the
class channel; instances = pixels whose strongest instance channel is that instance (where the class won), scored by
its mean channel value.
                                                      -> <segeval>/metrics_lifted.json (+ _border4), per_frame_lifted.csv
"""
import argparse, os, sys, time
from pathlib import Path
import cv2
import numpy as np

from semlift.segeval import Evaluator, load_ply_gaussians, log, read_json, write_json

C0 = 0.28209479177387814


def dc_colour(ply):
    from plyfile import PlyData
    v = PlyData.read(ply)["vertex"].data
    return np.stack([np.asarray(v[f"f_dc_{i}"], np.float32) for i in range(3)], 1) * C0 + 0.5


def recover_labels(plain, highlighted, classes, tol=2e-3, round_to=2):
    """-> inst (N,) int (0 = unlabelled, 1..K), inst_class [K] class index, report dict."""
    c = dc_colour(plain)
    inst = np.zeros(len(c), np.int64); inst_class, report = [], {}
    for path in highlighted:
        q = next((k for k in classes if f"_query_{k}" in Path(path).name), None)
        assert q is not None, f"cannot tell the queried class of {path} (expected *_query_<class>*)"
        h = dc_colour(path)
        assert h.shape == c.shape, f"{path} does not have the plain model's Gaussians"
        lab = np.abs(h - 0.7 * c).max(1) > tol
        ci = np.round((h[lab] - 0.35 * c[lab]) / 0.65, round_to)
        cols, idx = np.unique(ci, axis=0, return_inverse=True)
        clash = (inst[lab] > 0).sum()
        assert clash == 0, f"{clash} Gaussians labelled in two highlighted files"
        inst[np.flatnonzero(lab)] = len(inst_class) + 1 + idx.ravel()
        inst_class += [classes.index(q)] * len(cols)
        report[q] = dict(gaussians=int(lab.sum()), instances=len(cols),
                         per_instance=np.bincount(idx.ravel(), minlength=len(cols)).tolist())
    return inst, inst_class, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segeval", required=True, help="segeval output dir of the SAME plain splat (mapping.json, render/, gt/)")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--plain", required=True)
    ap.add_argument("--highlighted", nargs="+", required=True, help="highlighted copies, one per class (*_query_<class>*.ply)")
    ap.add_argument("--classes", nargs="+", default=["rock", "crater"])
    ap.add_argument("--train-transform", help="as segeval: sets the 3DGS near-plane cull to 0.2 s")
    ap.add_argument("--near-plane", type=float)
    ap.add_argument("--kernel-size", type=float, default=0.1, help="as segeval: mip 2D filter; 0 = classic 3DGS (SparseGS)")
    ap.add_argument("--opacity-thresh", type=float, default=0.3)
    ap.add_argument("--occlusion", choices=["all", "labelled-only"], default="all",
                    help="all: unlabelled Gaussians still occlude (physically correct); labelled-only: render the labelled "
                         "Gaussians alone")
    ap.add_argument("--rule", choices=["coverage", "argmax-bg"], default="argmax-bg",
                    help="coverage: class wins where labelled coverage >= --opacity-thresh; argmax-bg: unlabelled Gaussians "
                         "vote for background and the strongest of background / classes wins where total alpha >= thresh")
    ap.add_argument("--name", default="lifted", help="kind name / output suffix (metrics_<name>.json)")
    ap.add_argument("--min-area", type=int, default=100, help="smallest instance mask reported (px)")
    ap.add_argument("--panels", type=int, default=12)
    ap.add_argument("--ignore-border", type=int, nargs="*", default=[4])
    a = ap.parse_args(argv)
    import torch
    from gsplat import rasterization
    from pycocotools import mask as mask_util
    seg = Path(a.segeval)
    inst, inst_class, report = recover_labels(a.plain, a.highlighted, a.classes)
    K = len(inst_class)
    log(f"lifted labels: {report}")
    G = load_ply_gaussians(a.plain, "cuda")
    assert G["n"] == len(inst)
    onehot = torch.zeros((G["n"], K), dtype=torch.float32, device="cuda")
    lab = torch.from_numpy(inst).cuda()
    onehot[lab > 0, lab[lab > 0] - 1] = 1
    tt = read_json(a.train_transform) if a.train_transform else None
    near = a.near_plane if a.near_plane is not None else 0.2 * (float(tt["s"]) if tt else 1.0)
    eps2d, rmode = (a.kernel_size, "antialiased") if a.kernel_size > 0 else (0.3, "classic")
    cls_of = torch.tensor(inst_class, device="cuda")
    opac = G["opacities"] * (lab > 0).float() if a.occlusion == "labelled-only" else G["opacities"]
    ev = Evaluator(seg, a.clip, a.classes, a.panels, seg / "panels", borders=a.ignore_border)
    t0 = time.time()
    for k, r in enumerate(ev.views):
        Km = torch.tensor([[r["fx"], 0, r["cx"]], [0, r["fy"], r["cy"]], [0, 0, 1]], dtype=torch.float32, device="cuda")[None]
        vm = torch.linalg.inv(torch.tensor(r["c2w"], dtype=torch.float64)).float().cuda()[None]
        with torch.no_grad():
            img, alpha, _ = rasterization(G["means"], G["quats"], G["scales"], opac, onehot, vm, Km, r["W"], r["H"],
                                      near_plane=near, far_plane=1e10, eps2d=eps2d, rasterize_mode=rmode)
            I = img[0].permute(2, 0, 1).clamp(0, 1)                                   # (K, H, W) instance coverage
            S = torch.stack([I[cls_of == ci].sum(0) for ci in range(len(a.classes))]).clamp(0, 1)   # (C, H, W)
            cover = I.sum(0)
            if a.rule == "coverage":
                pred = torch.where(cover >= a.opacity_thresh, S.argmax(0) + 1, 0)
            else:
                al = alpha[0, ..., 0]
                full = torch.cat([(al - cover).clamp_min(0)[None], S])
                pred = torch.where(al >= a.opacity_thresh, full.argmax(0), 0)
            best = I.argmax(0)
        dets = []
        for i in range(K):
            m = ((best == i) & (pred == inst_class[i] + 1)).cpu().numpy()
            if m.sum() < a.min_area:
                continue
            rle = mask_util.encode(np.asfortranarray(m.astype(np.uint8))); rle["counts"] = rle["counts"].decode()
            dets.append(dict(image_id=k, category_id=inst_class[i] + 1, score=round(float(I[i][torch.from_numpy(m).cuda()].mean()), 5),
                             segmentation=rle))
        (seg / f"pred_{a.name}").mkdir(exist_ok=True)                    # label maps (0 bg, i + 1 = classes[i]) for figures
        cv2.imwrite(str(seg / f"pred_{a.name}" / f"{r['view']}.png"), pred.cpu().numpy().astype(np.uint8))
        ev.add(a.name, k, S.cpu().numpy(), pred.cpu().numpy(), dets, label="lifted 3D labels")
        if k % 50 == 0 or k == len(ev.views) - 1:
            log(f"  {k + 1}/{len(ev.views)}  [{time.time() - t0:.0f}s]")
    ev.write(seg, dict(method="lifted", occlusion=a.occlusion, rule=a.rule, plain=os.path.abspath(a.plain), highlighted=[os.path.abspath(p) for p in a.highlighted],
                       recovered=report, opacity_thresh=a.opacity_thresh, near_plane=near, rasterize_mode=rmode),
             name=f"metrics_{a.name}.json", csv_name=f"per_frame_{a.name}.csv")


if __name__ == "__main__":
    sys.exit(main())
