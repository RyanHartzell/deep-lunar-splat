"""Stage `world`: put the highlighted per-class splats of BOTH cameras into the metric, ground-aligned world frame (Z up, metres).
  reference (GoPro) -> world : ground.json
  source (mastcam)  -> world : ground o transform (composed here, so the source PLY is resampled once, not twice)
Outputs <out>/<dataset>_query_<class>_world.ply and the two composed transforms."""
import argparse, os
import numpy as np
from semlift.align import apply_transform
from semlift.common import read_json, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--crpnvs", required=True); ap.add_argument("--transform", required=True, help="align/transform.json (src -> ref)")
    ap.add_argument("--ground", required=True); ap.add_argument("--src_name", default="mastcam"); ap.add_argument("--ref_name", default="gopro")
    ap.add_argument("--src_query", required=True, help="dir with query_<class>.ply of the source splat"); ap.add_argument("--ref_query", required=True)
    ap.add_argument("--classes", nargs="+", default=["rock", "crater"]); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    A = read_json(a.transform); W = read_json(a.ground)
    sa, Ra, ta = A["s"], np.array(A["R"]), np.array(A["t"]); sw, Rw, tw = W["s"], np.array(W["R"]), np.array(W["t"])
    ref_T = dict(s=sw, R=Rw.tolist(), t=tw.tolist()); src_T = dict(s=sw * sa, R=(Rw @ Ra).tolist(), t=(sw * Rw @ ta + tw).tolist())
    assert abs(np.linalg.det(Rw @ Ra) - 1) < 1e-6
    write_json(f"{a.out}/{a.ref_name}_to_world.json", ref_T); write_json(f"{a.out}/{a.src_name}_to_world.json", src_T)
    for cls in a.classes:
        apply_transform(a.crpnvs, f"{a.out}/{a.src_name}_to_world.json", f"{a.src_query}/query_{cls}.ply", f"{a.out}/{a.src_name}_query_{cls}_world.ply")
        apply_transform(a.crpnvs, f"{a.out}/{a.ref_name}_to_world.json", f"{a.ref_query}/query_{cls}.ply", f"{a.out}/{a.ref_name}_query_{cls}_world.ply")
        print("wrote world-frame", cls)


if __name__ == "__main__":
    main()
