"""Stage `depth` (DA3 env): monocular depth priors for SparseGS. Writes <out>/<frame>.npy (float32, image size).
Intrinsics come from <scene>/camera.json. run_depth.py writes next to its input dir, so it runs in a temp dir."""
import argparse, pathlib, shutil, subprocess, sys
import cv2
import numpy as np
from semlift.common import read_json, xp


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--repo", required=True, help="Depth-Anything-3 dir (has run_depth.py)")
    ap.add_argument("--process_res", type=int, default=1008)
    a = ap.parse_args(); scene = pathlib.Path(a.scene).resolve(); out = pathlib.Path(a.out).resolve()
    cam = read_json(scene / "camera.json"); tmp = out / "_tmp"
    shutil.rmtree(tmp, ignore_errors=True); (tmp / "images").mkdir(parents=True)
    for p in sorted((scene / "images").glob("*.jpg")):
        (tmp / "images" / p.name).symlink_to(p)
    K = ",".join(str(cam[k]) for k in ("fx", "fy", "cx", "cy"))
    subprocess.run([sys.executable, "run_depth.py", "--input-dir", str(tmp / "images"), "--save-npz",
                    "--process-res", str(a.process_res), "--intrinsics", K], cwd=xp(a.repo), check=True)
    H, W = cam["h"], cam["w"]; n = 0
    for p in sorted((tmp / "da3_depth_3" / "npz").glob("*.npz")):
        d = np.squeeze(np.load(p)["depth"]).astype(np.float32)
        if d.shape != (H, W):
            d = cv2.resize(d, (W, H))
        np.save(out / (p.stem + ".npy"), d); n += 1
    shutil.rmtree(tmp); print("wrote", n, "depth maps", (H, W))


if __name__ == "__main__":
    main()
