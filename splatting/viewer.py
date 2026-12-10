"""Interactive browser viewer for a trained scene (viser): fly around the chunked splat and switch between RGB,
depth, alpha, latent-feature PCA and text relevancy.

    python -m splatting view data/splats/<scene> [--feature clip-b16_crop] [--port 8080]

Rendering goes through SplatModel.render_view, so the same frustum-culled chunk streaming as `render` applies. The
viewer camera is OpenCV-convention (x right, y down, z forward), which is what T_wc / render_view expect. While the
camera moves the image is rendered at a reduced resolution and refined once it settles.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import torch

from .render import LatentPCA, SplatModel, TextScorer, auto_range, colorize_depth, heat_overlay
from .train import MODEL_DIR

MODES = ("rgb", "depth", "alpha", "feature pca", "text cosine", "text query")


def _quat_wxyz(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def _T_wc(wxyz, position) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    w, x, y, z = wxyz
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = position
    return T


def available_features(scene) -> list[str]:
    d = scene.root / MODEL_DIR / "features"
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.is_dir() else []


def view(scene, feature: str | None = None, port: int = 8080, max_side: int = 960, frustums: bool = True,
         log=print):
    import viser

    feats = available_features(scene)
    if feature is None and feats:
        feature = feats[0]
    model = SplatModel(scene, feature)
    log(f"{len(model):,} Gaussians in {len(model.chunks)} chunk(s); feature set: {feature or 'none'}")
    pca = LatentPCA(scene.root / "features" / feature) if feature else None
    lock = threading.Lock()                 # one render at a time on the GPU
    scorer: dict = {"q": None, "s": None}

    server = viser.ViserServer(port=port)
    server.scene.set_up_direction("+z")

    has_text = model.codec is not None and bool(model.codec.meta.get("has_text"))
    modes = [m for m in MODES if model.codec is not None and (has_text or "text" not in m) or m in ("rgb", "depth", "alpha")]
    g_mode = server.gui.add_dropdown("Mode", modes, initial_value="rgb")
    g_query = server.gui.add_text("Query", initial_value="rock")
    g_tmpl = server.gui.add_text("Prompt template", initial_value="a photo of {}")
    g_auto = server.gui.add_checkbox("Auto range (cosine)", True)
    g_lo = server.gui.add_slider("Query lo", -1.0, 1.0, 0.005, 0.5)
    g_hi = server.gui.add_slider("Query hi", -1.0, 1.0, 0.005, 1.0)
    g_res = server.gui.add_slider("Max side (px)", 320, 1920, 32, max_side)
    g_alpha = server.gui.add_checkbox("Mask by alpha", True)
    g_view = server.gui.add_slider("Jump to view", 0, len(scene.views) - 1, 1, 0)
    g_go = server.gui.add_button("Go to view")
    g_stats = server.gui.add_markdown("")
    if not has_text:
        g_query.disabled = g_lo.disabled = g_hi.disabled = g_tmpl.disabled = g_auto.disabled = True

    K0, (W0, H0) = scene.K, scene.size_wh
    fy0 = K0[1, 1]
    fov0 = 2 * np.arctan(H0 / (2 * fy0))

    if frustums:
        for v in scene.views[::max(1, len(scene.views) // 60)]:
            T = scene.T_wc(v.idx)
            fr = server.scene.add_camera_frustum(
                f"/cams/{v.idx:06d}", fov=fov0, aspect=W0 / H0, scale=0.08, color=(255, 160, 0) if v.annotated else (120, 120, 120),
                wxyz=_quat_wxyz(T[:3, :3]), position=T[:3, 3])

            @fr.on_click
            def _(ev, i=v.idx):
                _goto(ev.client, i)

    upright = np.diag([-1.0, -1.0, 1.0, 1.0]) if scene.meta.get("camera", {}).get("clip_rotation_deg") == 180 \
        or "_r180" in str(scene.meta.get("clip", "")) else np.eye(4)

    def _goto(client, i: int):
        T = scene.T_wc(i) @ upright      # upside-down mount: jump to the view rolled upright
        with client.atomic():
            client.camera.wxyz = _quat_wxyz(T[:3, :3])
            client.camera.position = T[:3, 3]
            client.camera.look_at = T[:3, 3] + T[:3, 2] * 2.0
            client.camera.fov = fov0

    def _score(feat: torch.Tensor, kind: str) -> np.ndarray:
        key = (g_query.value.strip(), g_tmpl.value, kind)
        if scorer["q"] != key:      # text encoder stays loaded; only the prompt is re-encoded
            scorer["s"] = TextScorer(model, [key[0]], kind=kind, template=key[1], keep_model=True) if key[0] else None
            scorer["q"] = key
        return scorer["s"](feat)[..., 0] if scorer["s"] is not None else None

    def _render(client, side: int) -> np.ndarray:
        cam = client.camera
        aspect = cam.aspect
        w, h = (side, max(1, int(side / aspect))) if aspect >= 1 else (max(1, int(side * aspect)), side)
        fy = h / (2 * np.tan(cam.fov / 2))
        K = np.array([[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1.0]])
        mode = g_mode.value
        extra = ""
        t0 = time.perf_counter()
        with lock:
            r = model.render_view(_T_wc(cam.wxyz, cam.position), K, (w, h),
                                  features=mode in ("feature pca", "text query", "text cosine"))
            a = r["alpha"]
            rgb = (r["rgb"] * 255).astype(np.uint8)
            if mode == "rgb":
                img = rgb
            elif mode == "depth":
                img = colorize_depth(r["depth"] * (a > 0.5))
            elif mode == "alpha":
                img = (np.clip(a, 0, 1)[..., None].repeat(3, -1) * 255).astype(np.uint8)
            elif mode == "feature pca" and "feat" in r:
                img = pca(r["feat"].float().cpu().numpy(), a if g_alpha.value else None)
            elif mode == "text query" and "feat" in r:
                sc = _score(r["feat"], "score")
                img = rgb if sc is None else heat_overlay(rgb, sc, g_lo.value, g_hi.value)
            elif mode == "text cosine" and "feat" in r:
                sc = _score(r["feat"], "cosine")
                if sc is None:
                    img = rgb
                else:
                    lo, hi = auto_range(sc, a) if g_auto.value else (g_lo.value, g_hi.value)
                    img = heat_overlay(rgb, sc, lo, hi)
                    extra = f" · cos {np.percentile(sc[a > 0.5], 50) if (a > 0.5).any() else 0:.3f} median, " \
                            f"{sc.max():.3f} max · shown {lo:.3f} to {hi:.3f}"
            else:
                img = rgb
        dt = time.perf_counter() - t0
        g_stats.content = f"{w}x{h} · {dt * 1000:.0f} ms · {len(model._gpu['means']) if model._gpu else 0:,} on GPU" + extra
        return img

    def _client_loop(client):
        dirty = {"t": time.time(), "full": False}

        @client.camera.on_update
        def _(_cam):
            dirty["t"], dirty["full"] = time.time(), False

        def _touch(_ev=None):
            dirty["t"], dirty["full"] = time.time(), False

        for g in (g_mode, g_query, g_tmpl, g_auto, g_lo, g_hi, g_res, g_alpha):
            g.on_update(_touch)

        _goto(client, 0)
        last = None
        while client.client_id in server.get_clients():
            moving = time.time() - dirty["t"] < 0.25
            if dirty["t"] != last or (not moving and not dirty["full"]):
                side = int(g_res.value) // (3 if moving else 1)
                try:
                    img = _render(client, max(side, 160))
                    client.scene.set_background_image(img, format="jpeg", jpeg_quality=85 if moving else 95)
                except Exception as e:  # keep the viewer alive on a bad query / OOM
                    g_stats.content = f"render error: {e}"
                last = dirty["t"]
                dirty["full"] = not moving
            time.sleep(0.02)

    @server.on_client_connect
    def _(client):
        threading.Thread(target=_client_loop, args=(client,), daemon=True).start()

    @g_go.on_click
    def _(ev):
        _goto(ev.client, int(g_view.value))

    log(f"viewer at http://localhost:{port}  (ctrl-c to stop)")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        server.stop()
