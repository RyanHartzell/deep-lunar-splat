"""Stage `compare`: source-splat vs reference-splat comparison video in the shared (reference) frame.
Same virtual perspective camera for both panels; matched instances share a colour; overview orbits per class, a close-up
orbit per matched pair. "Up" and the metric scale come from ground.json; text is computed from the data."""
import argparse, json, math, re, sys, types
import numpy as np
import torch
from PIL import Image, ImageDraw
from semlift.common import PAL, xp, read_json
from semlift.gsutil import paint_gs
from semlift.video import BG, FG, MUT, ACC, font as f, Video


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, help="mip-splatting dir"); ap.add_argument("--src_ply", required=True, help="source splat in the reference frame")
    ap.add_argument("--ref_ply", required=True); ap.add_argument("--src_labels", required=True); ap.add_argument("--ref_labels", required=True)
    ap.add_argument("--matches", required=True); ap.add_argument("--transform", required=True); ap.add_argument("--ground", required=True)
    ap.add_argument("--align_log"); ap.add_argument("--out", required=True)
    ap.add_argument("--src_name", default="MASTCAM"); ap.add_argument("--ref_name", default="GOPRO")
    a = ap.parse_args(); sys.path.insert(0, xp(a.repo))
    from scene.cameras import MiniCam
    from gaussian_renderer import render, GaussianModel
    from utils.graphics_utils import getProjectionMatrix
    W, H, PW, PH, RW, RH = 1920, 1080, 950, 712, 1200, 900
    M = read_json(a.matches); mt = read_json(a.transform); gr = read_json(a.ground); mpu = gr["mpu"]
    pairs = M["pairs"]                                    # already thresholded by `match`
    for k, p in enumerate(pairs):
        p["col"] = PAL[k % 10]
    pipe = types.SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False); KS = 0.1; bg = torch.zeros(3, device="cuda")

    def load(ply, labdir):
        G = GaussianModel(3); G.load_ply(ply)
        return dict(G=G, inst=np.load(f"{labdir}/gaussian_instance.npy"), dc0=G._features_dc.clone(), rest0=G._features_rest.clone())
    A = load(a.src_ply, a.src_labels); B = load(a.ref_ply, a.ref_labels)
    UP = np.array(gr["normal"]); UP /= np.linalg.norm(UP)
    e1 = np.cross(UP, [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(UP, e1)
    FOVX = math.radians(62); FOVY = 2 * math.atan(math.tan(FOVX / 2) * RH / RW)
    PR = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=FOVX, fovY=FOVY).transpose(0, 1).cuda()

    def cam_at(eye, target):
        z = target - eye; z /= np.linalg.norm(z); y = -UP + UP.dot(z) * z; y /= np.linalg.norm(y); x = np.cross(y, z)
        Rw = np.stack([x, y, z]); T = -Rw @ eye; Mx = np.eye(4); Mx[:3, :3] = Rw; Mx[:3, 3] = T
        wv = torch.tensor(Mx, dtype=torch.float32).T.cuda()
        return MiniCam(RW, RH, FOVY, FOVX, 0.01, 100.0, wv, wv @ PR)

    def orbit(center, radius, el_deg, az0, az1, n):
        el = math.radians(el_deg)
        for t in np.linspace(az0, az1, n):
            t = math.radians(t); d = math.cos(el) * (math.cos(t) * e1 + math.sin(t) * e2) + math.sin(el) * UP
            yield center + radius * d, center
    C_all = np.array([d["c"] for d in M["gopro"].values()]).mean(0)

    def card(title, lines):
        im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im); d.text((90, 90), title, font=f(58, True), fill=FG)
        for k, (t, acc) in enumerate(lines):
            d.text((90, 230 + k * 62), t, font=f(34, acc), fill=ACC if acc else FG if k < 3 else MUT)
        return im

    def frame(l, r, head, sub, legend, foot):
        im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
        d.text((40, 24), head, font=f(46, True), fill=FG); d.text((40, 88), sub, font=f(26), fill=MUT)
        y = 150; im.paste(l, (10, y)); im.paste(r, (W - PW - 10, y))
        d.text((30, y + 12), f"{a.src_name.upper()} splat (aligned)", font=f(28, True), fill=(255, 255, 255)); d.text((W - PW + 10, y + 12), f"{a.ref_name.upper()} splat (reference)", font=f(28, True), fill=ACC)
        x = 40
        for name, col in legend:
            d.rectangle([x, y + PH + 28, x + 30, y + PH + 58], fill=tuple(int(255 * c) for c in col)); d.text((x + 42, y + PH + 25), name, font=f(28), fill=FG); x += 80 + 15 * len(name)
        d.text((40, y + PH + 80), foot, font=f(26), fill=MUT)
        return im
    vid = Video(a.out, W, H)
    t2i = lambda t: Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).resize((PW, PH))
    nr = sum(p["cls"] == "rock" for p in pairs); nc = sum(p["cls"] == "crater" for p in pairs)
    note = ""
    if a.align_log:                                       # rose-crpnvs prints the shared tags and the residual (in reference units)
        txt = open(a.align_log).read(); m1 = re.search(r"Common good markers: \[([^\]]*)\]", txt); m2 = re.search(r"Residual \(dst units\): mean=([\d.]+)", txt)
        note = (f"{len([x for x in m1.group(1).split(',') if x.strip()])} shared tags, " if m1 else "") + (f"{float(m2.group(1)) * mpu * 100:.1f} cm mean marker residual, " if m2 else "")
    dcm = sorted(p["dist"] * mpu * 100 for p in pairs if p["cls"] == "rock")
    vid.put(card("Cross-camera semantic splat comparison", [
        (f"{a.src_name.title()} splat vs {a.ref_name.title()} (reference) splat, same labels, same virtual camera", False),
        (f"Aligned with ArUco markers ({note}scale s = {mt['s']:.3f})", False),
        (f"{nr} rocks + {nc} craters matched across the two reconstructions", False),
        ("Matched instances share a colour. Centroid offset = distance between the two splats' instance centres.", False),
        (f"Metric scale from the tags (assumed {0.10*100:.0f} cm): {mpu:.3f} m per reference unit; centimetre values are approximate.", False)]), 150)
    with torch.no_grad():
        def run(head, sub, colA, colB, legend, foot, cams):
            paint_gs(A["G"], A["dc0"], A["rest0"], A["inst"], colA); paint_gs(B["G"], B["dc0"], B["rest0"], B["inst"], colB)
            for eye, tgt in cams:
                c = cam_at(eye, tgt)
                vid.put(frame(t2i(render(c, A["G"], pipe, bg, KS)["render"]), t2i(render(c, B["G"], pipe, bg, KS)["render"]), head, sub, legend, foot))
        for cls, nm in (("rock", "rocks"), ("crater", "craters")):
            ps = [p for p in pairs if p["cls"] == cls]
            if not ps:
                continue
            run(f'Query: "{cls}"', f"{len(ps)} matched {nm}, one colour per matched pair", {p["mast"]: p["col"] for p in ps}, {p["gopro"]: p["col"] for p in ps},
                [(f"#{p['mast']} = #{p['gopro']}", p["col"]) for p in ps], "Legend: source id = reference id. Overview orbit; both splats rendered from identical poses.",
                orbit(C_all, 3.6, 38, 0, 300, 450))
        for p in pairs:
            cm = np.array(M["mast"][str(p["mast"])]["c"]); cg = np.array(M["gopro"][str(p["gopro"])]["c"]); tgt = (cm + cg) / 2
            ext = max(M["gopro"][str(p["gopro"])]["ext"], M["mast"][str(p["mast"])]["ext"]); R = float(np.clip(5 * ext if p["cls"] == "rock" else 2.8 * ext + 0.8, 0.7, 3.2))
            az0 = math.degrees(math.atan2((tgt - C_all).dot(e2), (tgt - C_all).dot(e1)))
            run(f'Query: {p["cls"]}  ({a.src_name.lower()} #{p["mast"]}  <->  {a.ref_name.lower()} #{p["gopro"]})', "single-instance close-up orbit",
                {p["mast"]: p["col"]}, {p["gopro"]: p["col"]}, [(f"{p['cls']} #{p['mast']} / #{p['gopro']}", p["col"])],
                f"Centroid offset between the two splats: {p['dist']:.2f} units (~{p['dist']*mpu*100:.0f} cm)  |  instance radius ~{ext:.2f} units",
                orbit(tgt, R, 24, az0 - 60, az0 + 60, 150))
            print("done", p, flush=True)
    res = [("Aligned splats: matched rocks sit " + (f"{dcm[0]:.0f}-{dcm[-1]:.0f} cm apart (median {np.median(dcm):.0f} cm)." if dcm else "n/a."), False),
           (f"{len(M['mast']) - len(pairs)} source and {len(M['gopro']) - len(pairs)} reference instances have no counterpart and are not shown.", False)]
    vid.put(card("Result", res), 120); vid.close(); print("video written", a.out)


if __name__ == "__main__":
    main()
