"""Stage `scene`: the 3DGS source dir <out>/{images,masks,semantic,sparse/0,camera.json}.

--camera known : prep/ is already undistorted; copy it and the SfM model.
--camera self  : undistort frames + masks with the SfM-estimated OPENCV camera (masks nearest-neighbour), and write the
                 model with a PINHOLE camera (poses/points unchanged; 3DGS ignores the 2D observations)."""
import argparse, pathlib, shutil
import cv2
import numpy as np
from semlift.common import read_json, write_json


def write_points_ply(sparse_dir):
    """points3D.ply next to the model, as the 3DGS readers expect. They would otherwise create it on first load, i.e. mutate this
    stage's output from a downstream stage."""
    import pycolmap
    rec = pycolmap.Reconstruction(str(sparse_dir)); pts = list(rec.points3D.values()); n = len(pts)
    a = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    a["x"], a["y"], a["z"] = (np.array([p.xyz for p in pts]).T if n else ([], [], []))
    if n:
        a["red"], a["green"], a["blue"] = np.array([p.color for p in pts], dtype=np.uint8).T
    hdr = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n + "".join(f"property float {k}\n" for k in ("x", "y", "z", "nx", "ny", "nz"))
           + "".join(f"property uchar {k}\n" for k in ("red", "green", "blue")) + "end_header\n")
    with open(pathlib.Path(sparse_dir) / "points3D.ply", "wb") as f:
        f.write(hdr.encode()); f.write(a.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep", required=True); ap.add_argument("--colmap", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--camera", choices=["known", "self"], required=True)
    a = ap.parse_args(); prep = pathlib.Path(a.prep); sfm = pathlib.Path(a.colmap) / "sfm"; out = pathlib.Path(a.out)
    sp = out / "sparse" / "0"; sp.mkdir(parents=True, exist_ok=True)
    for sub in ("images", "masks", "semantic"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if a.camera == "known":
        for sub in ("images", "masks", "semantic"):
            for p in sorted((prep / sub).iterdir()):
                shutil.copy2(p, out / sub / p.name)
        shutil.copy2(prep / "camera.json", out / "camera.json")
        for f in ("cameras.bin", "images.bin", "points3D.bin", "frames.bin", "rigs.bin", "points3D.ply"):
            if (sfm / f).exists():
                shutil.copy2(sfm / f, sp / f)
        write_points_ply(sp); print("copied scene from", sfm); return
    import pycolmap
    rec = pycolmap.Reconstruction(str(sfm)); assert len(rec.cameras) == 1, "expected a single shared camera"
    cam = next(iter(rec.cameras.values()))
    fx, fy, cx, cy, k1, k2, p1, p2 = cam.params; W, H = cam.width, cam.height
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]); D = np.array([k1, k2, p1, p2])
    Kn, _ = cv2.getOptimalNewCameraMatrix(K, D, (W, H), 0, (W, H))
    m1, m2 = cv2.initUndistortRectifyMap(K, D, None, Kn, (W, H), cv2.CV_32FC1)
    for p in sorted((prep / "images").glob("*.jpg")):
        cv2.imwrite(str(out / "images" / p.name), cv2.remap(cv2.imread(str(p)), m1, m2, cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 98])
        for sub in ("masks", "semantic"):
            q = prep / sub / (p.stem + ".png")
            if q.exists():
                cv2.imwrite(str(out / sub / q.name), cv2.remap(cv2.imread(str(q), -1), m1, m2, cv2.INTER_NEAREST))
    cam.model = "PINHOLE"; cam.params = [Kn[0, 0], Kn[1, 1], Kn[0, 2], Kn[1, 2]]
    rec.write(str(sp)); write_points_ply(sp)
    write_json(out / "camera.json", {"model": "PINHOLE", "w": W, "h": H, "fx": Kn[0, 0], "fy": Kn[1, 1], "cx": Kn[0, 2], "cy": Kn[1, 2]})
    print("Kn", Kn.tolist())


if __name__ == "__main__":
    main()
