"""Stage `query`: for each class, write a PLY in which that class's instances are highlighted in the RGB splat.
Background: dimmed in RGB space (dim 0.7). Selected instances: 35% original colour + 65% instance colour, SH rest x0.3.
Optional --preview <frame names>: side-by-side (RGB | highlighted) renders next to the PLYs."""
import argparse, json, os
import numpy as np
from plyfile import PlyData, PlyElement
from semlift.common import C0, pal


def highlight(v, inst, ids, dim=0.7):
    v = v.copy()
    dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1); rest = [n for n in v.dtype.names if n.startswith("f_rest_")]
    orig = dc * C0 + 0.5                                      # true RGB (DC term)
    dc = (orig * dim - 0.5) / C0                              # darken in RGB space (scaling the DC would wash toward grey)
    for r in rest:
        v[r] *= dim
    for i in ids:
        m = inst == i
        dc[m] = ((0.35 * orig[m] + 0.65 * pal(i)) - 0.5) / C0
        for r in rest:
            v[r][m] *= 0.3
    for k in range(3):
        v[f"f_dc_{k}"] = dc[:, k]
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ply", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True, help="output dir")
    ap.add_argument("--classes", nargs="+", default=["rock", "crater"]); ap.add_argument("--dim", type=float, default=0.7)
    ap.add_argument("--preview", nargs="*", help="frame names to render"); ap.add_argument("--variant", default="mip")
    ap.add_argument("--repo"); ap.add_argument("--run"); ap.add_argument("--scene"); ap.add_argument("--depth"); ap.add_argument("--iteration", type=int, default=30000)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(f"{a.labels}/meta.json")); inst = np.load(f"{a.labels}/gaussian_instance.npy")
    v = PlyData.read(a.ply)["vertex"].data; assert len(v) == len(inst), f"{len(v)} Gaussians in PLY, {len(inst)} labels"
    outs = {}
    for cls in a.classes:
        ids = [int(i) for i, c in meta["instances"].items() if c == cls]
        assert ids, f"no instances of class {cls}"
        print(f"{cls}: instances {ids}, {np.isin(inst, ids).sum()} Gaussians highlighted")
        outs[cls] = f"{a.out}/query_{cls}.ply"
        PlyData([PlyElement.describe(highlight(v, inst, ids, a.dim), "vertex")]).write(outs[cls]); print("wrote", outs[cls])
    if a.preview:
        import torch, torchvision
        from semlift.gsutil import load_gs
        gs = load_gs(a.variant, a.repo, a.run, a.iteration, a.scene, a.depth); cams = {c.image_name: c for c in gs.cams}
        from gaussian_renderer import GaussianModel
        os.makedirs(f"{a.out}/previews", exist_ok=True)
        with torch.no_grad():
            for cls, p in outs.items():
                G0 = GaussianModel(3); G0.load_ply(p)
                if hasattr(gs.G, "filter_3D"):
                    G0.filter_3D = gs.G.filter_3D
                for n in a.preview:
                    im = torch.cat([gs.R(cams[n])["render"], gs.R(cams[n], G0)["render"]], 2)
                    torchvision.utils.save_image(im, f"{a.out}/previews/{cls}_{n}.png")


if __name__ == "__main__":
    main()
