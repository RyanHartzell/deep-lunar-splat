"""Stage `align`: align the source splat (mastcam) to the reference splat (GoPro) with rose-crpnvs `align.py`
(ArUco markers -> RANSAC Umeyama similarity). ICP is skipped: with two shared tags it made the marker residual worse.
rose-crpnvs does not rescale mip-splatting's `filter_3D`; this stage does (see `fix_filter_3d`).
Writes <out>/transform.json (x_ref = s R x_src + t), <out>/aligned.ply (source splat in the reference frame), <out>/align.log."""
import argparse, os, re, subprocess, sys
import numpy as np
from plyfile import PlyData, PlyElement
from semlift.common import xp, read_json, write_json


def fix_filter_3d(ply, s):
    p = PlyData.read(ply); v = p["vertex"].data.copy()
    if "filter_3D" in v.dtype.names:
        v["filter_3D"] *= s
        PlyData([PlyElement.describe(v, "vertex")]).write(ply)
    return "filter_3D" in v.dtype.names


def apply_transform(crpnvs, transform_json, src_ply, out_ply):
    """Apply a saved similarity transform to a splat PLY (positions, log-scales, quaternions, SH) and fix filter_3D."""
    r = subprocess.run([sys.executable, f"{xp(crpnvs)}/postprocess/align.py", "--src-ply", src_ply, "--load-transform", transform_json,
                        "--skip-icp", "--output", out_ply], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout + r.stderr)
    fix_filter_3d(out_ply, read_json(transform_json)["s"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--crpnvs", required=True); ap.add_argument("--src_scene", required=True); ap.add_argument("--dst_scene", required=True)
    ap.add_argument("--src_ply", required=True); ap.add_argument("--out", required=True); ap.add_argument("--marker_size", type=float, default=0.10)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    cmd = [sys.executable, f"{xp(a.crpnvs)}/postprocess/align.py", "--src-colmap", f"{a.src_scene}/sparse/0", "--src-images", f"{a.src_scene}/images",
           "--dst-colmap", f"{a.dst_scene}/sparse/0", "--dst-images", f"{a.dst_scene}/images", "--src-ply", a.src_ply,
           "--output", f"{a.out}/aligned.ply", "--save-transform", f"{a.out}/transform.json", "--skip-icp", "--marker-size", str(a.marker_size)]
    r = subprocess.run(cmd, capture_output=True, text=True); open(f"{a.out}/align.log", "w").write(r.stdout + r.stderr); print(r.stdout[-1500:])
    if r.returncode:
        sys.exit(f"align.py failed, see {a.out}/align.log")
    T = read_json(f"{a.out}/transform.json"); has = fix_filter_3d(f"{a.out}/aligned.ply", T["s"])
    print(f"s = {T['s']:.4f}; filter_3D {'rescaled' if has else 'absent (not mip-splatting)'}")


if __name__ == "__main__":
    main()
