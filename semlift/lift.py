"""Stage `lift`: lift 2D instance masks onto Gaussians by depth-tested multi-view voting.

For every labelled view each Gaussian centre is projected; it votes for the mask instance under it if it is not hidden
(its camera-space z <= alpha-normalised rendered depth * (1+depth_tol)). Masks are eroded by `border` px and the clean
background is the complement of the dilated union, so boundary pixels never vote. A Gaussian takes its top instance if it
got >= min_votes and >= min_share of its visible votes and opacity > 0.1.
Writes <out>/gaussian_instance.npy (int16), gaussian_class.npy (int8), meta.json."""
import argparse, json, os
import cv2
import numpy as np
import torch
from semlift.gsutil import load_gs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=["mip", "sparsegs"], required=True); ap.add_argument("--repo", required=True)
    ap.add_argument("--run", required=True, help="run dir holding model/"); ap.add_argument("--scene", required=True, help="shared 3DGS scene dir")
    ap.add_argument("--depth", help="SparseGS depth priors dir (the SparseGS Scene needs it)")
    ap.add_argument("--masks", required=True, help="dir of uint16 instance-id PNGs, named like the images")
    ap.add_argument("--labels", required=True, help="labeler labels.json (objects: id -> category)"); ap.add_argument("--out", required=True)
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--depth_tol", type=float, default=0.10); ap.add_argument("--border", type=int, default=4)
    ap.add_argument("--min_votes", type=int, default=2); ap.add_argument("--min_share", type=float, default=0.25)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    objs = {o["id"]: o["category"] for o in json.load(open(a.labels))["objects"]}; NK = max(objs) + 1
    with torch.no_grad():
        gs = load_gs(a.variant, a.repo, a.run, a.iteration, a.scene, a.depth); G, R = gs.G, gs.R
        xyz = G.get_xyz; N = xyz.shape[0]
        votes = torch.zeros(N, NK, dtype=torch.int32, device="cuda"); vis = torch.zeros(N, dtype=torch.int32, device="cuda")
        ker = np.ones((2 * a.border + 1,) * 2, np.uint8)
        for cam in gs.cams:
            mpath = os.path.join(a.masks, cam.image_name + ".png")
            if not os.path.exists(mpath):
                continue
            m = cv2.imread(mpath, -1).astype(np.int32); H, W = m.shape
            valid = ~cv2.dilate((m > 0).astype(np.uint8), ker).astype(bool)      # clean background
            lab = np.where(valid, 0, -1)
            for i in np.unique(m[m > 0]):                                          # eroded instances
                lab[cv2.erode((m == i).astype(np.uint8), ker).astype(bool)] = i
            lab = torch.from_numpy(lab).cuda()
            homog = torch.cat([xyz, torch.ones(N, 1, device="cuda")], 1)
            z = (homog @ cam.world_view_transform)[:, 2]                            # row-vector convention
            dimg = R(cam, override_color=z[:, None].repeat(1, 3))["render"][0]
            aimg = R(cam, override_color=torch.ones(N, 3, device="cuda"))["render"][0]
            depth = torch.where(aimg > 0.3, dimg / aimg.clamp_min(1e-4), torch.full_like(dimg, 1e9))
            clip = homog @ cam.full_proj_transform; w = clip[:, 3].clamp_min(1e-6)
            u = ((clip[:, 0] / w + 1) * W - 1) / 2; v = ((clip[:, 1] / w + 1) * H - 1) / 2
            ui, vi = u.round().long(), v.round().long()
            ok = (z > 0.01) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            ui, vi = ui.clamp(0, W - 1), vi.clamp(0, H - 1)
            ok &= z <= depth[vi, ui] * (1 + a.depth_tol)
            l = lab[vi, ui]; ok &= l >= 0
            idx = ok.nonzero()[:, 0]; vis[idx] += 1; votes[idx, l[idx]] += 1
        best_n, best = votes[:, 1:].max(1); best = best + 1
        keep = (best_n >= a.min_votes) & (best_n.float() / vis.clamp_min(1) >= a.min_share) & (G.get_opacity.squeeze() > 0.1)
        inst = torch.where(keep, best, torch.zeros_like(best)).cpu().numpy().astype(np.int16)
        cls_names = ["background"] + sorted(set(objs.values()))
        cls = np.array([0] + [cls_names.index(objs[i]) for i in range(1, NK)])[inst].astype(np.int8)
        np.save(os.path.join(a.out, "gaussian_instance.npy"), inst); np.save(os.path.join(a.out, "gaussian_class.npy"), cls)
        json.dump({"classes": cls_names, "instances": {str(i): objs[i] for i in objs}, "iteration": gs.sc.loaded_iter, "n_gaussians": int(N),
                   "n_labelled": int((inst > 0).sum()), "per_instance": {str(i): int((inst == i).sum()) for i in objs},
                   "args": {k: getattr(a, k) for k in ("depth_tol", "border", "min_votes", "min_share")}},
                  open(os.path.join(a.out, "meta.json"), "w"), indent=1)
        print("Gaussians", N, "labelled", int((inst > 0).sum()), "never-visible", int((vis == 0).sum()))
        for i in objs:
            print(f"instance {i} ({objs[i]}): {(inst == i).sum()} gaussians")


if __name__ == "__main__":
    main()
