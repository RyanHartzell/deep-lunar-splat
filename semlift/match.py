"""Stage `match`: centroid of every labelled instance in the shared (reference) frame; match source <-> reference
instances of the same class with the Hungarian algorithm on centroid distance.
Writes <out> = {pairs (accepted, dist < max_dist), rejected, mast: {id: {cls, c, ext}}, gopro: {...}} (keys `mast`/`gopro` kept for the video stage)."""
import argparse, json
import numpy as np
from plyfile import PlyData
from scipy.optimize import linear_sum_assignment
from semlift.common import write_json


def cents(xyz, labdir, min_gauss=20):
    inst = np.load(f"{labdir}/gaussian_instance.npy"); meta = json.load(open(f"{labdir}/meta.json"))["instances"]; out = {}
    assert len(inst) == len(xyz), f"{len(xyz)} Gaussians vs {len(inst)} labels in {labdir}"
    for i, c in meta.items():
        m = inst == int(i)
        if m.sum() >= min_gauss:
            p = xyz[m]; med = np.median(p, 0); d = np.linalg.norm(p - med, axis=1); keep = d < 3 * np.median(d) + 1e-6   # drop floaters
            out[int(i)] = dict(cls=c, c=p[keep].mean(0), n=int(m.sum()), ext=float(np.percentile(np.linalg.norm(p[keep] - p[keep].mean(0), axis=1), 90)))
    return out


def xyz_of(ply):
    v = PlyData.read(ply)["vertex"].data
    return np.stack([v["x"], v["y"], v["z"]], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src_ply", required=True, help="source splat already in the reference frame"); ap.add_argument("--ref_ply", required=True)
    ap.add_argument("--src_labels", required=True); ap.add_argument("--ref_labels", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max_dist", type=float, default=0.6, help="a Hungarian pair farther apart than this (reference-frame units) is not a match")
    a = ap.parse_args()
    M = cents(xyz_of(a.src_ply), a.src_labels); Gp = cents(xyz_of(a.ref_ply), a.ref_labels)
    for tag, X in (("source", M), ("reference", Gp)):
        print(f"{tag} instances:"); [print(" ", i, d["cls"], np.round(d["c"], 2), "ext", round(d["ext"], 3), "n", d["n"]) for i, d in X.items()]
    mi, gi = list(M), list(Gp)
    D = np.array([[np.linalg.norm(M[x]["c"] - Gp[y]["c"]) if M[x]["cls"] == Gp[y]["cls"] else 1e9 for y in gi] for x in mi])
    r, c = linear_sum_assignment(D); pairs, rejected = [], []
    for x, y in zip(r, c):
        if D[x, y] >= 1e8:
            continue                                           # different classes: never a candidate
        ok = D[x, y] < a.max_dist
        print(f"source {mi[x]} ({M[mi[x]]['cls']}) <-> reference {gi[y]}  dist {D[x, y]:.3f} (reference-frame units)" + ("" if ok else f"  REJECTED (>= {a.max_dist})"))
        (pairs if ok else rejected).append(dict(mast=mi[x], gopro=gi[y], cls=M[mi[x]]["cls"], dist=float(D[x, y])))
    ser = lambda X: {k: dict(cls=d["cls"], c=d["c"].tolist(), ext=d["ext"]) for k, d in X.items()}
    write_json(a.out, dict(max_dist=a.max_dist, pairs=pairs, rejected=rejected, mast=ser(M), gopro=ser(Gp)))


if __name__ == "__main__":
    main()
