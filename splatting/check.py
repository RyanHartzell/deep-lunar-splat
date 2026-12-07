"""`check`: does the metric reconstruction agree with the survey and the sensors?

Three independent metric sources meet in `world`: mocap poses (Rosey bag), RealSense depth (MastCam bag), and the
landmark survey (costmap bags). Nothing in training rescales the scene, so disagreement shows up here:

  * depth vs pose     per-view residual of each view's depth against the surface the other views saw
                      (from prepare; bad = pose / time-sync / extrinsics error)
  * render vs depth   rendered expected depth vs sensor depth per view (median relative error)
  * splat vs survey   for every landmark: height of the reconstructed surface at the landmark xy vs the surveyed z,
                      and for rocks the relief above the ground ring around them
"""

from __future__ import annotations

import json

import numpy as np
import torch

from .render import SplatModel


def check(scene, n_views: int = 20, log=print) -> dict:
    rep: dict = {}
    res = [v.residual_m for v in scene.views if v.residual_m is not None]
    if res:
        worst = sorted(((v.residual_m, v.idx) for v in scene.views if v.residual_m is not None), reverse=True)[:5]
        rep["depth_vs_pose"] = {"median_m": float(np.median(res)), "p90_m": float(np.percentile(res, 90)),
                                "worst_views": [{"view": i, "residual_m": r} for r, i in worst]}
        log(f"depth vs pose consistency: median {np.median(res) * 100:.1f} cm, p90 {np.percentile(res, 90) * 100:.1f} cm; "
            f"worst views {[i for _, i in worst]}")

    model = SplatModel(scene, None)
    idx = [v.idx for v in scene.views if v.has_depth]
    idx = idx[:: max(1, len(idx) // n_views)]
    rel = []
    for i in idx:
        r = model.render_view(scene.T_wc(i), scene.K, scene.size_wh, features=False)
        d = scene.depth(i)
        m = (d > 0) & (r["alpha"] > 0.5)
        if m.sum() > 100:
            rel.append(float(np.median(np.abs(r["depth"][m] - d[m]) / d[m])))
    if rel:
        rep["render_vs_depth"] = {"median_rel": float(np.median(rel)), "views": len(rel)}
        log(f"rendered vs sensor depth: median relative error {np.median(rel):.2%} over {len(rel)} views")

    if scene.landmarks:
        g = {k: torch.cat([c[k] for c in model.chunks.values()]) for k in ("means", "opacities")}
        xyz = g["means"].numpy()
        solid = torch.sigmoid(g["opacities"]).numpy() > 0.3
        xyz = xyz[solid]
        rows = []
        for lm in scene.landmarks:
            p = np.asarray(lm["xyz"])
            dxy = np.linalg.norm(xyz[:, :2] - p[:2], axis=1)
            inner = xyz[dxy < 0.08]
            ring = xyz[(dxy > 0.35) & (dxy < 0.6)]
            if len(inner) < 10:
                rows.append({"name": lm["name"], "kind": lm["kind"], "status": "not reconstructed"})
                continue
            top = float(np.percentile(inner[:, 2], 95))
            ground = float(np.median(ring[:, 2])) if len(ring) > 10 else None
            row = {"name": lm["name"], "kind": lm["kind"], "survey_z": float(p[2]), "splat_top_z": top,
                   "dz_m": top - float(p[2]), "n": int(len(inner))}
            if ground is not None:
                row["relief_m"] = top - ground
            rows.append(row)
        rep["landmarks"] = rows
        ok = [r for r in rows if "dz_m" in r]
        if ok:
            dz = np.array([r["dz_m"] for r in ok])
            log(f"survey vs splat: {len(ok)}/{len(rows)} landmarks reconstructed; surface z - survey z "
                f"median {np.median(dz) * 100:+.1f} cm, MAD {np.median(np.abs(dz - np.median(dz))) * 100:.1f} cm")
            for r in rows:
                if "dz_m" in r:
                    rel_s = f", relief {r['relief_m'] * 100:.1f} cm" if "relief_m" in r else ""
                    log(f"  {r['name']:<28} {r['kind']:<7} dz {r['dz_m'] * 100:+6.1f} cm{rel_s}")
                else:
                    log(f"  {r['name']:<28} {r['kind']:<7} {r['status']}")
    (scene.root / "check.json").write_text(json.dumps(rep, indent=1))
    return rep
