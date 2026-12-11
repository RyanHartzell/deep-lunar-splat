"""Stage `sfm`: hloc (SuperPoint + LightGlue, NetVLAD retrieval) -> COLMAP model in <out>/sfm.

--camera known : single PINHOLE camera initialised from prep/camera.json (bundle adjustment may refine fx, fy slightly).
--camera self  : single OPENCV camera, intrinsics estimated by the reconstruction.
Pairs = sequential window + top-N retrieval pairs."""
import argparse, pathlib
import pycolmap
from hloc import extract_features, match_features, pairs_from_retrieval, reconstruction
from semlift.common import read_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--camera", choices=["known", "self"], required=True)
    ap.add_argument("--retrieval", type=int, default=20, help="NetVLAD pairs per image")
    ap.add_argument("--window", type=int, default=5, help="sequential neighbours per image")
    a = ap.parse_args(); prep = pathlib.Path(a.prep); images = prep / "images"; out = pathlib.Path(a.out)
    names = sorted(p.name for p in images.glob("*.jpg"))
    fconf = extract_features.confs["superpoint_max"]; mconf = match_features.confs["superpoint+lightglue"]
    feats = extract_features.main(fconf, images, out)
    glob_f = extract_features.main(extract_features.confs["netvlad"], images, out)
    S = set()
    for i, n in enumerate(names):
        for j in range(i + 1, min(i + 1 + a.window, len(names))):
            S.add((n, names[j]))
    pairs_from_retrieval.main(glob_f, out / "pairs_retr.txt", num_matched=a.retrieval)
    for line in open(out / "pairs_retr.txt"):
        x, y = line.split(); S.add((x, y) if x < y else (y, x))
    pairs = out / "pairs.txt"; pairs.write_text("\n".join(f"{x} {y}" for x, y in sorted(S)))
    matches = match_features.main(mconf, pairs, fconf["output"], out)
    if a.camera == "known":
        cam = read_json(prep / "camera.json")
        opts = dict(camera_model="PINHOLE", camera_params=",".join(str(cam[k]) for k in ("fx", "fy", "cx", "cy")))
    else:
        opts = dict(camera_model="OPENCV")
    model = reconstruction.main(out / "sfm", images, pairs, feats, matches, camera_mode=pycolmap.CameraMode.SINGLE, image_options=opts)
    print("registered", model.num_reg_images(), "of", len(names), "points", model.num_points3D())
    print(model.cameras)


if __name__ == "__main__":
    main()
