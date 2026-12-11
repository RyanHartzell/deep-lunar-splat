"""Stage `train`: 3DGS training with mip-splatting or SparseGS. Both read a staging dir <run>/scene of symlinks
(images, sparse, and for SparseGS depths) onto the shared scene, so the model's cfg_args never point into other stages."""
import argparse, os, pathlib, subprocess, sys, shlex
from semlift.common import xp, stage_scene

SPARSEGS_DEFAULT = ("--beta 5.0 --lambda_pearson 0.05 --lambda_local_pearson 0.15 --box_p 128 --p_corr 0.5 --lambda_diffusion 0 "
                    "--step_ratio 0.99 --lambda_reg 0.1 --prune_sched 20000 --prune_perc 0.98 --prune_exp 7.5")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=["mip", "sparsegs"], required=True)
    ap.add_argument("--repo", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--run", required=True,
                    help="run dir; writes <run>/scene (symlinks), <run>/model, <run>/train.log")
    ap.add_argument("--depth", help="SparseGS: dir of <frame>.npy depth priors")
    ap.add_argument("--iterations", type=int, default=30000)
    ap.add_argument("--eval", action="store_true", help="mip: hold out test views")
    ap.add_argument("--data_device", default="cuda", help="cpu keeps all cameras off the GPU (needed for ~600 full-res SparseGS views)")
    ap.add_argument("--extra", default="", help="extra args, space separated; SparseGS defaults are used when empty")
    a = ap.parse_args(); run = pathlib.Path(xp(a.run)); model = run / "model"
    if a.variant == "sparsegs":
        assert a.depth, "--depth required for sparsegs"
    stage = stage_scene(run, a.scene, a.depth if a.variant == "sparsegs" else None)
    N = str(a.iterations)
    if a.variant == "mip":
        cmd = [sys.executable, "train.py", "-s", stage, "-m", str(model), "-r", "1", "--iterations", N, "--test_iterations", "-1", "--save_iterations", N]
        if a.eval:
            cmd.append("--eval")
    else:
        cmd = [sys.executable, "train.py", "--source_path", stage, "--model_path", str(model), "--data_device", a.data_device,
               *shlex.split(a.extra or SPARSEGS_DEFAULT), "--iterations", N, "--checkpoint_iterations", N, "--save_iterations", N, "-r", "1"]
    print(" ".join(cmd), flush=True)
    with open(run / "train.log", "w") as log:
        subprocess.run(cmd, cwd=xp(a.repo), stdout=log, stderr=subprocess.STDOUT, check=True)
    assert (model / "point_cloud" / f"iteration_{N}" / "point_cloud.ply").exists(), "training did not write the final PLY"


if __name__ == "__main__":
    main()
