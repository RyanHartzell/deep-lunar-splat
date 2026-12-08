"""Stage `ground`: ground plane of the reference (GoPro) COLMAP frame -> metric, Z-up world frame.

RANSAC plane on the sparse points (3 cm inlier threshold), SVD refinement, normal oriented to the camera side.
World: metres (scaled by mpu from `scale`), Z = plane normal, X = main spread of the inliers, origin = inlier centroid.
Writes <out> with the similarity transform ref-frame -> world: x_w = s * R @ x + t (s = mpu), plus plane diagnostics.
The file can be passed to rose-crpnvs align.py --load-transform."""
import argparse, os
import numpy as np
import pycolmap
from semlift.common import read_json, write_json


def ransac(P, thr, rng, it=5000):
    best = None
    for _ in range(it):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a); l = np.linalg.norm(n)
        if l < 1e-9:
            continue
        n /= l; m = np.abs((P - a) @ n) < thr
        if best is None or m.sum() > best[0].sum():
            best = (m, n, a)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", required=True); ap.add_argument("--scale", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--thresh_m", type=float, default=0.03); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); mpu = read_json(a.scale)["mpu"]
    rec = pycolmap.Reconstruction(f"{a.scene}/sparse/0"); rng = np.random.default_rng(a.seed)
    P = np.array([p.xyz for p in rec.points3D.values()]); C = np.array([im.projection_center() for im in rec.images.values()])
    thr = a.thresh_m / mpu
    m, n, _ = ransac(P, thr, rng)
    for _ in range(3):                                         # refine on inliers
        c0 = P[m].mean(0); n = np.linalg.svd(P[m] - c0)[2][2]; m = np.abs((P - c0) @ n) < thr
    rms = float(np.sqrt((((P[m] - c0) @ n) ** 2).mean()) * mpu)
    if ((C - c0) @ n).mean() < 0:
        n = -n                                                 # cameras are above ground
    h = ((C - c0) @ n) * mpu
    Q = P[m] - c0; Q = Q - np.outer(Q @ n, n); x = np.linalg.svd(Q)[2][0]; x = x - n * (x @ n); x /= np.linalg.norm(x)
    Rw = np.stack([x, np.cross(n, x), n]); t = -mpu * Rw @ c0
    print(f"plane: {m.sum()}/{len(P)} inliers, rms {rms*100:.2f} cm, cameras {h.mean():.2f} m above (min {h.min():.2f}, max {h.max():.2f})")
    write_json(a.out, dict(s=mpu, R=Rw.tolist(), t=t.tolist(), mpu=mpu, normal=n.tolist(), origin=c0.tolist(), inliers=int(m.sum()), n_points=len(P),
                           plane_rms_m=rms, camera_height_m=dict(mean=float(h.mean()), min=float(h.min()), max=float(h.max()))))


if __name__ == "__main__":
    main()
