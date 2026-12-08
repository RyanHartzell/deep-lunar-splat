"""Stage `metrics`: one metrics.json (track with `dvc metrics show/diff`).
 coverage : rose-crpnvs Coverage Score of each dataset's SfM model
 scale    : metres per unit + tag statistics         ground : plane fit quality, camera height
 align    : similarity transform src->ref            match  : cross-camera instance matches (cm, via the reference mpu)
 lift     : labelled Gaussians per dataset/variant   world  : sanity of the world-frame PLYs (ground at z~0, instance heights)"""
import argparse, importlib.util, json, os
from pathlib import Path
import numpy as np
from semlift.common import xp, read_json, write_json


def coverage(crpnvs, scene):
    spec = importlib.util.spec_from_file_location("compute_cs", f"{xp(crpnvs)}/coverage/compute_cs.py"); cs = importlib.util.module_from_spec(spec); spec.loader.exec_module(cs)
    images, pts = cs.load_reconstruction(cs.resolve_sparse_dir(Path(scene) / "sparse" / "0"))
    diag = cs.cam_diagonal(images); warf, nw = cs.compute_warf(images, pts, sample=20000); wapd = cs.compute_wapd(nw, diag)
    return dict(CS=round(cs.coverage_score(warf, wapd), 4), WARF=round(warf, 4), WAPD=round(wapd, 3), n_images=len(images), n_points=len(pts))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True); ap.add_argument("--align", required=True); ap.add_argument("--world", required=True)
    ap.add_argument("--crpnvs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", required=True); ap.add_argument("--variants", nargs="+", default=["mip"])
    ap.add_argument("--src", default="mastcam"); ap.add_argument("--ref", default="gopro"); ap.add_argument("--world_variant", default="mip")
    a = ap.parse_args(); out = {}
    out["coverage"] = {d: coverage(a.crpnvs, f"{a.work}/{d}/scene") for d in a.datasets}
    out["scale"] = {d: {k: v for k, v in read_json(f"{a.work}/{d}/scale.json").items() if k in ("n_markers", "mpu", "scale_error_pct", "scale_spread_pct")} for d in a.datasets}
    g = read_json(f"{a.work}/{a.ref}/ground.json"); mpu = g["mpu"]
    out["ground"] = dict(inliers=g["inliers"], n_points=g["n_points"], plane_rms_cm=round(g["plane_rms_m"] * 100, 2), camera_height_m=round(g["camera_height_m"]["mean"], 2), normal=[round(x, 4) for x in g["normal"]])
    T = read_json(f"{a.align}/transform.json"); R = np.array(T["R"])
    out["align"] = dict(scale=round(T["s"], 4), rotation_deg=round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), 2))
    Mt = read_json(f"{a.align}/matches.json")
    dist_cm = {c: [round(p["dist"] * mpu * 100, 1) for p in Mt["pairs"] if p["cls"] == c] for c in ("rock", "crater")}
    out["match"] = dict(n_src=len(Mt["mast"]), n_ref=len(Mt["gopro"]), n_pairs=len(Mt["pairs"]), max_dist_units=Mt.get("max_dist"), dist_cm=dist_cm,
                        rejected=[dict(cls=p["cls"], src=p["mast"], ref=p["gopro"], dist_cm=round(p["dist"] * mpu * 100, 1)) for p in Mt.get("rejected", [])])
    out["lift"] = {}
    for d in a.datasets:
        for v in a.variants:
            p = f"{a.work}/{d}/{v}/labels/meta.json"
            if os.path.exists(p):
                m = read_json(p); inst = np.load(f"{a.work}/{d}/{v}/labels/gaussian_class.npy")
                out["lift"][f"{d}/{v}"] = dict(n_gaussians=len(inst), n_labelled=int((inst > 0).sum()), **{f"n_{c}": int((inst == i).sum()) for i, c in enumerate(m["classes"]) if i})
    from plyfile import PlyData
    out["world"] = {}
    for d, lab in ((a.src, f"{a.work}/{a.src}/{a.world_variant}/labels"), (a.ref, f"{a.work}/{a.ref}/{a.world_variant}/labels")):
        p = f"{a.world}/{a.world_variant}/{d}_query_rock_world.ply"
        if not os.path.exists(p):
            continue
        v = PlyData.read(p)["vertex"].data; X = np.stack([v["x"], v["y"], v["z"]], 1); op = 1 / (1 + np.exp(-v["opacity"]))
        inst = np.load(f"{lab}/gaussian_instance.npy"); cl = read_json(f"{lab}/meta.json")["instances"]
        h = {f"{c}#{i}": round(float(np.median(X[inst == int(i), 2])), 3) for i, c in cl.items() if (inst == int(i)).sum() >= 20}
        z = np.percentile(X[op > 0.5, 2], [5, 25, 50])
        out["world"][d] = dict(opaque_z_p5_p25_p50_m=[round(float(x), 3) for x in z], instance_median_z_m=h)
    write_json(a.out, out); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
