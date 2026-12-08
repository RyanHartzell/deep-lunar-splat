"""Stage `conops`: ConOps-style video for one dataset/variant: pipeline card, then flythroughs along the capture path with
"query" highlights (rock, crater, both). Everything printed on the cards is read from the data (frame counts, Gaussian counts)."""
import argparse, os, json
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as Rot, Slerp
from semlift.common import pal, n_registered
from semlift.gsutil import load_gs, paint_gs
from semlift.video import BG, FG, MUT, ACC, font as f, Video


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=["mip", "sparsegs"], required=True); ap.add_argument("--repo", required=True)
    ap.add_argument("--run", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--depth"); ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--label", default="rover camera"); ap.add_argument("--iteration", type=int, default=30000)
    a = ap.parse_args()
    W, H, PW, PH = 1920, 1080, 1600, 900; SP = a.variant == "sparsegs"
    meta = json.load(open(f"{a.labels}/meta.json")); inst = np.load(f"{a.labels}/gaussian_instance.npy")
    with torch.no_grad():
        gs = load_gs(a.variant, a.repo, a.run, a.iteration, a.scene, a.depth); G = gs.G
        cams = sorted(gs.cams, key=lambda c: c.image_name); N = G.get_xyz.shape[0]
        nreg = n_registered(f"{a.scene}/sparse/0"); c0 = cams[0]
        ncls = {c: int(np.isin(inst, [int(i) for i, k in meta["instances"].items() if k == c]).sum()) for c in sorted(set(meta["instances"].values()))}

        def card(title, sub, boxes=None, active=None):
            im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
            d.text((90, 70), title, font=f(58, True), fill=FG); d.text((90, 150), sub, font=f(30), fill=MUT)
            if boxes:
                bw, bh, gap = 270, 250, 54; x0 = (W - (len(boxes) * bw + (len(boxes) - 1) * gap)) // 2; y = 380
                for i, (h, t) in enumerate(boxes):
                    x = x0 + i * (bw + gap); on = active is None or i <= active
                    d.rounded_rectangle([x, y, x + bw, y + bh], 16, outline=ACC if on else (60, 66, 78), width=3, fill=(24, 28, 37))
                    d.text((x + 22, y + 22), f"{i+1}", font=f(44, True), fill=ACC if on else MUT)
                    d.text((x + 22, y + 90), h, font=f(30, True), fill=FG if on else MUT)
                    for k, line in enumerate(t.split("\n")):
                        d.text((x + 22, y + 140 + k * 30), line, font=f(22), fill=MUT)
                    if i < len(boxes) - 1:
                        d.polygon([(x + bw + 10, y + 115), (x + bw + 44, y + 125), (x + bw + 10, y + 135)], fill=ACC if on else (60, 66, 78))
            return im

        def frame(r, head, sub, legend):
            im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
            d.text((60, 30), head, font=f(46, True), fill=FG); d.text((60, 92), sub, font=f(26), fill=MUT)
            im.paste(r, ((W - PW) // 2, 160)); x = (W - PW) // 2 + 20
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
            od.rounded_rectangle([x - 12, 1010, x - 12 + sum(60 + 14 * len(n) + 30 for n, _ in legend) + 10, 1056], 10, fill=(0, 0, 0, 150))
            im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"); d = ImageDraw.Draw(im)
            for name, col in legend:
                d.rectangle([x, 1016, x + 28, 1044], fill=tuple(int(255 * c) for c in col)); d.text((x + 40, 1012), name, font=f(26), fill=FG); x += 60 + 14 * len(name) + 30
            return im

        gtxt = f"{N/1e6:.2f}M" if N >= 1e6 else f"{N/1e3:.0f}k"
        title, sub = "Semantic splat ConOps", f"Labelled {a.label} imagery -> 3D Gaussian Splat -> queryable rocks & craters"
        steps = [("Capture", f"{a.label}\n{len(cams)} frames @ {c0.image_width}x{c0.image_height}"), ("Label", "SAM2 instance tracks\n" + " / ".join(sorted(set(meta["instances"].values())))),
                 ("Register", f"hloc SuperPoint+LightGlue\n{nreg}/{len(cams)} in COLMAP"),
                 ("Reconstruct", f"SparseGS 3DGS (DA3 depth priors)\n{gtxt} Gaussians" if SP else f"mip-splatting 3DGS\n{gtxt} Gaussians"),
                 ("Lift", "Depth-tested multi-view\nvoting onto Gaussians"), ("Query", '"show rocks / craters"\n-> highlighted instances')]
        vid = Video(a.out, W, H)
        for k in range(len(steps)):
            vid.put(card(title, sub, steps, k), 20)
        vid.put(card(title, sub, steps, None), 30)
        C = np.array([-c.R @ c.T for c in cams]); Rs = Rot.from_matrix(np.array([c.R for c in cams]))
        STEPS = 4; ts = np.linspace(0, len(cams) - 1, (len(cams) - 1) * STEPS + 1); sl = Slerp(np.arange(len(cams)), Rs)
        Ci = np.stack([np.interp(ts, np.arange(len(cams)), C[:, k]) for k in range(3)], 1)
        k = 9; Ci = np.stack([np.convolve(np.pad(Ci[:, j], k // 2, mode="edge"), np.ones(k) / k, "valid") for j in range(3)], 1)   # smooth
        Ri = sl(ts).as_matrix()
        from scene.cameras import MiniCam

        def mk(i):
            Rw = Ri[i].T; T = -Rw @ Ci[i]; M = np.eye(4); M[:3, :3] = Rw; M[:3, 3] = T
            wv = torch.tensor(M, dtype=torch.float32).T.cuda()
            return MiniCam(c0.image_width, c0.image_height, c0.FoVy, c0.FoVx, c0.znear, c0.zfar, wv, wv @ c0.projection_matrix)
        dc0, rest0 = G._features_dc.clone(), G._features_rest.clone()
        t2i = lambda t: Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).resize((PW, PH))
        nof = lambda c: sum(1 for k_ in meta["instances"].values() if k_ == c)
        segs = [('Query: "rock"', f"{nof('rock')} labelled rock instances", ["rock"]), ('Query: "crater"', f"{nof('crater')} labelled crater instances", ["crater"]),
                ('Query: "rock" + "crater"', "all labelled instances, one colour per instance", ["rock", "crater"])]
        for head, sub_, classes in segs:
            ids = [int(i) for i, c in meta["instances"].items() if c in classes]
            paint_gs(G, dc0, rest0, inst, {i: pal(i) for i in ids})
            legend = [(f"{meta['instances'][str(i)]} #{i}", pal(i)) for i in ids if (inst == i).sum() > 20]
            for n in range(len(ts)):
                vid.put(frame(t2i(gs.R(mk(n))["render"]), head, sub_, legend))
            print("done", head, flush=True)
        vid.put(card("Result", "Rocks and craters are now queryable instances inside the splat.",
                     [("Outputs", "query_rock.ply\nquery_crater.ply"), ("Labelled", "\n".join(f"{c}: {n} Gaussians" for c, n in ncls.items())),
                      ("Coverage", f"{int((inst > 0).sum())} of {N}\nGaussians labelled")]), 90)
        vid.close(); print("video written", a.out)


if __name__ == "__main__":
    main()
