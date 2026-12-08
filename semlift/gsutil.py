"""3DGS helpers shared by lift / query / conops: load a trained model through the mip-splatting or SparseGS repo, paint SH colours."""
import os, sys, types
import numpy as np
from semlift.common import C0, xp, stage_scene


def load_gs(variant, repo, run, iteration, scene, depth=None):
    model = os.path.join(xp(run), "model"); scene = stage_scene(run, scene, depth if variant == "sparsegs" else None)
    sys.path.insert(0, xp(repo))
    from argparse import ArgumentParser
    from scene import Scene
    from gaussian_renderer import render, GaussianModel
    from arguments import ModelParams, PipelineParams, get_combined_args
    sp = variant == "sparsegs"
    sys.argv = ["x", "-m", model, "--iteration", str(iteration), "-s", scene]
    p = ArgumentParser(); mp = ModelParams(p, sentinel=True); pp = PipelineParams(p)
    p.add_argument("--iteration", type=int, default=-1)
    args = get_combined_args(p); ma = mp.extract(args)
    import torch
    G = GaussianModel(ma.sh_degree)
    sc = Scene(ma, G, load_iteration=iteration, shuffle=False, **({"mode": "eval"} if sp else {}))
    pipe = pp.extract(args); bg = torch.zeros(3, device="cuda"); ks = None if sp else ma.kernel_size
    R = (lambda cam, G_=None, **k: render(cam, G_ or G, pipe, bg, **k)) if sp else \
        (lambda cam, G_=None, **k: render(cam, G_ or G, pipe, bg, ks, **k))
    return types.SimpleNamespace(G=G, sc=sc, pipe=pipe, bg=bg, ks=ks, R=R, ma=ma, sparsegs=sp,
                                 cams=sc.getTrainCameras() + sc.getTestCameras())


def paint_gs(G, dc0, rest0, inst, colors, dim=0.7):
    """Dim the whole splat in RGB space (not toward grey) and tint selected instances: colors = {instance_id: rgb}."""
    import torch
    orig = dc0 * C0 + 0.5
    G._features_dc.copy_((orig * dim - 0.5) / C0); G._features_rest.copy_(rest0 * dim)
    for i, col in colors.items():
        m = torch.from_numpy(inst == i).cuda()
        if m.any():
            c = torch.tensor(col, dtype=torch.float32, device="cuda").view(1, 1, 3)
            G._features_dc[m] = ((0.35 * orig[m] + 0.65 * c) - 0.5) / C0; G._features_rest[m] = rest0[m] * 0.3
