"""Costmap tab: surveyed landmarks -> an editable costmap, and -> labels for the open clip.

Left:   pick a landmark survey (a dir of rock / crater / flag bags with /pointcloud), costmap parameters, save.
Centre: the costmap (click a landmark to select it) with the clip's camera track, and the landmark list
        (kind, radius override, include, jump to the frame where it's closest).
Right:  TF for the open clip (rover bag, URDF, mocap body ≡ marker link), a frame preview with the landmarks
        projected into it (and depth masks on demand), and seeding into the label store.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from nicegui import ui

from . import costmap as cmod
from . import gt, render
from .depth import DepthSource
from .landmarks import KINDS, Landmark, find_surveys, load_survey
from .store import STUFF, THING
from .tf import find_tf_bags

KIND_RGB = {"rock": (245, 245, 245), "crater": (110, 200, 255), "flag": (120, 245, 130), "other": (215, 160, 255)}
MAP_TARGET_W = 820
METHODS = {"backproj": "Backprojection → SAM 2 prompts", "depth_masks": "Depth → masks (no SAM 2)",
           "depth_prompts": "Depth → SAM 2 prompts (box + point)"}


@dataclass
class Hooks:
    job: Callable           # async job(label, fn, *args) -> result | None (runs fn in a thread with the progress bar)
    goto: Callable          # goto(frame) in the label view
    after_seed: Callable    # refresh the label view after objects were added
    notify_err: Callable


@dataclass
class CState:
    survey: Path | None = None
    landmarks: list[Landmark] = field(default_factory=list)
    params: cmod.CostmapParams = field(default_factory=cmod.CostmapParams)
    cm: cmod.Costmap | None = None
    selected: str | None = None
    saved_to: Path | None = None
    tf_cfg: gt.TfConfig = field(default_factory=gt.TfConfig)
    tf_loaded_once: bool = False
    rover_pinned: Path | None = None    # rover bag chosen on the landing page (kept across clips)
    auto_tf: bool = False               # load TF when the tab opens on a new clip (set by `preset`)
    geom: gt.ClipGeometry | None = None
    geom_info: dict = field(default_factory=dict)
    geom_clip: Path | None = None
    depth: DepthSource | None = None
    depth_clip: Path | None = None
    preview_masks: dict = field(default_factory=dict)   # frame -> {name: mask}
    seed: gt.SeedParams = field(default_factory=lambda: gt.SeedParams(kinds=("rock", "crater")))
    method: str = "backproj"
    on_existing: str = "skip"
    report: str = ""


def survey_key(survey: Path, root: Path) -> str:
    survey, root = Path(survey).resolve(), Path(root).resolve()
    rel = survey.relative_to(root) if survey.is_relative_to(root) else Path(survey.parent.name) / survey.name
    return "__".join(rel.parts)


def build(S, cfg, h: Hooks):
    if getattr(S, "cmap", None) is None:
        S.cmap = CState(tf_cfg=gt.TfConfig(urdf=cfg.urdf))
    C: CState = S.cmap
    ui_ = {}

    def out_dir() -> Path | None:
        return cfg.labels_root / "costmaps" / survey_key(C.survey, cfg.survey_root) if C.survey else None

    def radius_of(lm: Landmark) -> float:
        return C.params.radius_of(lm)

    # ---------------- survey + costmap ----------------
    def survey_options():
        return {str(p): str(p.relative_to(cfg.survey_root)) if p.is_relative_to(cfg.survey_root) else str(p)
                for p in find_surveys(cfg.survey_root)}

    async def load(path: str | Path | None = None):
        p = Path(path or survey_path.value or survey_select.value or "").expanduser()
        if not p.is_dir():
            ui.notify(f"not a directory: {p}", type="warning")
            return
        lms = await h.job("reading landmark survey", load_survey, p)
        if lms is None:
            return
        if not lms:
            ui.notify(f"no point-cloud bags under {p}", type="warning")
            return
        C.survey, C.landmarks, C.selected = p.resolve(), lms, None
        params, edits = cmod.load_edits(out_dir())
        if params:
            C.params = params
            sync_param_inputs()
        for l in C.landmarks:
            e = edits.get(l.name)
            if e:
                l.kind = e.get("kind") or l.kind
                l.radius, l.include = e.get("radius"), bool(e.get("include", True))
        C.preview_masks = {}
        rebuild()
        counts = {k: sum(l.kind == k for l in lms) for k in KINDS}
        ui.notify(f"{len(lms)} landmarks: " + ", ".join(f"{v} {k}" for k, v in counts.items() if v)
                  + (" (restored saved edits)" if edits else ""), type="positive")

    def rebuild(refresh_list: bool = True):
        C.cm = cmod.build(C.landmarks, C.params) if C.landmarks else None
        draw_map()
        if refresh_list:  # (not while the user types into a row: that would drop the input's focus)
            landmark_list.refresh()
        draw_preview()

    def set_param(name: str, value, kind: str | None = None):
        if value is None:
            return
        if kind:
            C.params.radius[kind] = float(value)
        else:
            setattr(C.params, name, value)
        rebuild()

    def sync_param_inputs():
        for k, el in ui_.get("params", {}).items():
            el.value = C.params.radius[k[2:]] if k.startswith("r:") else getattr(C.params, k)

    async def save():
        if not C.cm:
            ui.notify("load a survey first", type="warning")
            return
        d = await h.job("saving costmap", cmod.save, C.cm, C.landmarks, C.params, out_dir(), str(C.survey))
        if d:
            C.saved_to = d
            saved_label.set_text(f"saved {d.relative_to(cfg.labels_root)}/costmap.{{png,yaml,npy,json}}")
            ui.notify(f"saved {d}", type="positive")

    # ---------------- map ----------------
    def map_scale() -> int:
        return max(1, int(round(MAP_TARGET_W / max(C.cm.shape[1], 1)))) if C.cm else 1

    def draw_map():
        if not C.cm:
            map_img.set_source(render.to_png_data_url(np.full((300, 500, 3), 30, np.uint8)))
            map_img.content = ""
            map_hint.set_text("load a landmark survey")
            return
        s = map_scale()
        map_img.set_source(render.to_png_data_url(cmod.render(C.cm, s)))
        aspect = C.cm.shape[1] / max(C.cm.shape[0], 1)
        map_img.style(replace=f"image-rendering:pixelated;cursor:crosshair;width:min(100%, calc(60vh * {aspect:.4f}))")
        draw_map_overlay()
        x0, x1, y0, y1 = C.cm.extent
        map_hint.set_text(f"{C.cm.shape[1]}×{C.cm.shape[0]} cells @ {C.cm.resolution:g} m · "
                          f"x {x0:.1f}…{x1:.1f}, y {y0:.1f}…{y1:.1f} m · 1 m grid · click a landmark to select it")

    def px(xy) -> np.ndarray:
        return C.cm.world_to_cell(np.asarray(xy, float)) * map_scale()

    def draw_map_overlay():
        if not C.cm:
            return
        s, res = map_scale(), C.cm.resolution
        H, W = C.cm.shape[0] * s, C.cm.shape[1] * s
        x0, x1, y0, y1 = C.cm.extent
        parts = []
        for x in range(int(np.ceil(x0)), int(np.floor(x1)) + 1):
            u = px([x, y0])[0]
            parts.append(f'<line x1="{u:.1f}" x2="{u:.1f}" y1="0" y2="{H}" stroke="#ffffff" stroke-opacity="'
                         f'{0.45 if x == 0 else 0.12}" stroke-width="1"/>')
            parts.append(f'<text x="{u + 2:.1f}" y="{H - 4}" fill="#bbb" font-size="11">{x}</text>')
        for y in range(int(np.ceil(y0)), int(np.floor(y1)) + 1):
            v = px([x0, y])[1]
            parts.append(f'<line y1="{v:.1f}" y2="{v:.1f}" x1="0" x2="{W}" stroke="#ffffff" stroke-opacity="'
                         f'{0.45 if y == 0 else 0.12}" stroke-width="1"/>')
            parts.append(f'<text x="3" y="{v - 2:.1f}" fill="#bbb" font-size="11">{y}</text>')
        if len(C.cm.workspace) >= 3:
            pts = " ".join(f"{u:.1f},{v:.1f}" for u, v in px(C.cm.workspace))
            parts.append(f'<polygon points="{pts}" fill="none" stroke="#7df58a" stroke-width="1.5" '
                         f'stroke-dasharray="6 4"/>')
        for l in C.landmarks:
            u, v = px(l.xyz[:2])
            r = radius_of(l) / res * s
            col = "rgb(%d,%d,%d)" % KIND_RGB.get(l.kind, (255, 255, 255))
            op = 1.0 if l.include else 0.35
            sel = l.name == C.selected
            parts.append(f'<circle cx="{u:.1f}" cy="{v:.1f}" r="{r:.1f}" fill="none" stroke="{col}" '
                         f'stroke-opacity="{op}" stroke-width="{3 if sel else 1.2}"/>')
            parts.append(f'<circle cx="{u:.1f}" cy="{v:.1f}" r="{5 if sel else 3}" fill="{"#ffd400" if sel else col}" '
                         f'fill-opacity="{op}"/>')
            parts.append(f'<text x="{u + 6:.1f}" y="{v - 6:.1f}" fill="{col}" fill-opacity="{op}" font-size="12" '
                         f'font-weight="{"bold" if sel else "normal"}">{l.name}</text>')
        g = current_geom()
        if g is not None:
            P = g.cam_positions()
            ok = g.valid
            if ok.any():
                # break the track where the pose is invalid
                segs, cur = [], []
                for i in range(len(P)):
                    if ok[i]:
                        cur.append(px(P[i, :2]))
                    elif cur:
                        segs.append(cur)
                        cur = []
                if cur:
                    segs.append(cur)
                for sg in segs:
                    pts = " ".join(f"{u:.1f},{v:.1f}" for u, v in sg)
                    parts.append(f'<polyline points="{pts}" fill="none" stroke="#4fc3ff" stroke-width="2" '
                                 f'stroke-opacity="0.85"/>')
            f = S.frame
            if 0 <= f < len(g) and g.valid[f]:
                T = g.T_wc[f]
                K, w = g.K, g.hw[1]
                c = px(T[:3, 3][:2])
                for uu in (0.0, w - 1.0):  # horizontal FOV edges (raw camera rays at the principal row)
                    d = T[:3, :3] @ np.array([(uu - K[0, 2]) / K[0, 0], 0.0, 1.0])
                    d2 = d[:2] / max(np.linalg.norm(d[:2]), 1e-9)
                    e = px(T[:3, 3][:2] + 2.5 * d2)
                    parts.append(f'<line x1="{c[0]:.1f}" y1="{c[1]:.1f}" x2="{e[0]:.1f}" y2="{e[1]:.1f}" '
                                 f'stroke="#ffd400" stroke-width="1.5" stroke-opacity="0.9"/>')
                parts.append(f'<circle cx="{c[0]:.1f}" cy="{c[1]:.1f}" r="6" fill="#ffd400"/>')
        map_img.content = "".join(parts)

    def on_map_mouse(e):
        if not C.cm or e.type != "mousedown":
            return
        xy = C.cm.cell_to_world(np.array([e.image_x, e.image_y]) / map_scale())
        best, bd = None, np.inf
        for l in C.landmarks:
            d = float(np.hypot(*(np.asarray(l.xyz[:2]) - xy)))
            if d < bd:
                best, bd = l, d
        tol = max(0.3, 12 * C.cm.resolution / map_scale())
        cost = C.cm.cost_at(xy)
        cursor_label.set_text(f"x {xy[0]:.2f}  y {xy[1]:.2f} m · cost {cost}"
                              + (f" · {best.name} {bd:.2f} m away" if best else ""))
        if best is not None and bd <= max(tol, radius_of(best)):
            select(best.name)

    def select(name: str | None):
        C.selected = name
        draw_map_overlay()
        landmark_list.refresh()
        draw_preview()

    # ---------------- landmark list ----------------
    def edit(l: Landmark, attr: str, value):
        if attr == "radius":
            value = None if value in (None, "") or value <= 0 else float(value)
        setattr(l, attr, value)
        rebuild(refresh_list=attr == "kind")

    def closest_frame(l: Landmark) -> int | None:
        g = current_geom()
        if g is None:
            return None
        v = gt.landmark_views(g, [l], radius_of)[0]
        ok = np.nonzero(v.centre_in & (v.z > C.seed.min_range))[0]  # well inside the image, prefer the nearest
        if not len(ok):
            ok = np.nonzero(v.any_in)[0]
        return int(ok[np.argmin(v.rng[ok])]) if len(ok) else None

    def jump(l: Landmark):
        f = closest_frame(l)
        if f is None:
            ui.notify(f"{l.name} is never in view in this clip" if current_geom() else "load TF for the clip first",
                      type="warning")
            return
        C.selected = l.name
        set_frame(f)

    @ui.refreshable
    def landmark_list():
        if not C.landmarks:
            ui.label("no survey loaded").classes("text-grey-7 text-sm")
            return
        with ui.row().classes("w-full text-xs text-grey-7 no-wrap gap-1 items-center"):
            ui.label("").classes("w-4")
            ui.label("name").classes("w-28")
            ui.label("kind").classes("w-24")
            ui.label("x, y, z (m)").classes("w-40")
            ui.label("spread").classes("w-14")
            ui.label("radius m").classes("w-24")
            ui.label("use").classes("w-10")
        for l in C.landmarks:
            sel = l.name == C.selected
            r, g_, b = KIND_RGB.get(l.kind, (255, 255, 255))
            with ui.row().classes("w-full no-wrap gap-1 items-center" + (" bg-amber-1" if sel else "")):
                ui.element("div").classes("w-4").style(f"width:12px;height:12px;border-radius:6px;"
                                                       f"background:rgb({r},{g_},{b});border:1px solid #888")
                ui.label(l.name).classes("w-28 text-sm" + (" text-weight-bold" if sel else "")) \
                    .style("cursor:pointer").on("click", lambda n=l.name: select(n)).tooltip("select")
                ui.select(list(KINDS), value=l.kind, on_change=lambda e, l=l: edit(l, "kind", e.value)) \
                    .props("dense borderless options-dense").classes("w-24")
                ui.label(", ".join(f"{v:.2f}" for v in l.xyz)).classes("w-40 mono")
                ui.label(f"{l.spread * 100:.1f} cm").classes("w-14 text-xs " + (
                    "text-negative" if l.spread > 0.05 else "text-grey-7")).tooltip(
                    f"RMS distance of the {l.n_points} survey points from the median ({l.frame})")
                ui.number(value=l.radius, placeholder=f"{C.params.radius.get(l.kind, 0.25):g}", min=0, step=0.05,
                          format="%.2f", on_change=lambda e, l=l: edit(l, "radius", e.value)) \
                    .props("dense borderless clearable").classes("w-24").tooltip("blank = the kind's default radius")
                ui.checkbox(value=l.include, on_change=lambda e, l=l: edit(l, "include", bool(e.value))) \
                    .props("dense").classes("w-10")
                ui.button(icon="visibility", on_click=lambda l=l: jump(l)).props("dense flat size=sm") \
                    .tooltip("go to the frame with the closest full view of it (needs TF)")

    # ---------------- TF / geometry ----------------
    def current_geom() -> gt.ClipGeometry | None:
        if C.geom is not None and S.clip is not None and C.geom_clip == S.clip.root:
            return C.geom
        return None

    def tf_status_text() -> str:
        if S.clip is None:
            return "open a clip in the Label tab"
        if S.clip.is_video:
            return "video clip: no rover data to project landmarks with"
        if current_geom() is None:
            return "TF not loaded for this clip"
        i = C.geom_info
        lines = [i["path"], f"rover bag: {Path(i['rover_bag']).name} · urdf: {i['urdf']}",
                 f"pose valid on {i['valid_frames']}/{len(S.clip)} frames · raw camera "
                 f"{'rolled 180° vs' if i['flipped'] else 'same as'} {i['camera_frame']} ({i.get('camera_model', '?')})",
                 f"camera clock offset {i.get('camera_time_offset_ms', 0):+.1f} ms · base Δ rpy "
                 f"{i.get('base_correction_rpy_deg') or 'none'}"
                 + (f" · rig calib: {Path(i['rig_calib_path']).name}" if i.get("rig_calib_path")
                    else " · no rig_calib.json next to the rover bag (python -m rigcalib <session dir>)")]
        lines += i.get("notes", [])
        return "\n".join(lines)

    async def load_tf():
        if S.clip is None:
            ui.notify("open a clip in the Label tab first", type="warning")
            return
        if S.clip.is_video:
            ui.notify("video clips have no rover data (TF / mocap)", type="warning")
            return
        C.tf_cfg.rover_bag = Path(rover_select.value) if rover_select.value else None
        C.tf_cfg.urdf = Path(urdf_input.value).expanduser() if urdf_input.value else None
        C.tf_cfg.mocap_body = body_select.value or None
        C.tf_cfg.marker_link = marker_select.value or None
        C.tf_cfg.camera_flipped = {"auto": None, "yes": True, "no": False}[flip_select.value]
        try:
            vals = [float(x) for x in corr_input.value.replace(",", " ").split()] if corr_input.value.strip() else []
            if vals and len(vals) != 3:
                raise ValueError
        except ValueError:
            ui.notify("base correction: three numbers (roll pitch yaw, degrees), or blank", type="warning")
            return
        C.tf_cfg.base_correction_rpy_deg = vals or None
        if C.tf_cfg.urdf and not C.tf_cfg.urdf.is_file():
            ui.notify(f"URDF not found: {C.tf_cfg.urdf}", type="warning")
            return
        clip = S.clip

        def work():
            fr = clip.frames
            bags = find_tf_bags(Path(clip.meta["bag"]), fr[0]["log_time_ns"], fr[-1]["log_time_ns"])
            geom, info = gt.build_geometry(clip, C.tf_cfg)
            return bags, geom, info

        res = await h.job("loading TF + poses", work)
        if res is None:
            tf_status.set_text("TF failed (see the error), check the rover bag / URDF / mocap alias")
            return
        bags, C.geom, C.geom_info = res
        C.geom_clip, C.tf_loaded_once = clip.root, True
        opts = {"": "(auto: best overlap)"} | {str(b): f"{b.name} ({c:.0%})" for b, c in bags}
        if C.tf_cfg.rover_bag and str(C.tf_cfg.rover_bag) not in opts:
            opts[str(C.tf_cfg.rover_bag)] = C.tf_cfg.rover_bag.name
        rover_select.set_options(opts, value=str(C.tf_cfg.rover_bag) if C.tf_cfg.rover_bag else "")
        body_select.set_options({"": "(auto)"} | {b: b for b in C.geom_info["mocap_bodies"]},
                                value=C.tf_cfg.mocap_body or "")
        marker_select.set_options({"": "(auto)"} | {m: m for m in C.geom_info["marker_candidates"]},
                                  value=C.tf_cfg.marker_link or "")
        tf_status.set_text(tf_status_text())
        C.preview_masks = {}
        draw_map_overlay()
        draw_preview()

    def ensure_depth() -> DepthSource:
        if C.depth is None or C.depth_clip != S.clip.root:
            C.depth, C.depth_clip = DepthSource(S.clip, color_info=gt.color_camera_info(S.clip)), S.clip.root
        return C.depth

    # ---------------- preview ----------------
    def set_frame(f: int):
        if S.clip is None:
            return
        f = int(np.clip(f, 0, len(S.clip) - 1))
        h.goto(f)
        if frame_slider.value != f:
            frame_slider.value = f  # -> on_change -> refresh
        else:
            refresh_frame()

    def refresh_frame():
        draw_map_overlay()
        draw_preview()

    def draw_preview():
        if S.clip is None:
            prev_img.set_source(render.to_data_url(np.zeros((360, 640, 3), np.uint8)))
            prev_info.set_text("open a clip in the Label tab")
            return
        f = min(S.frame, len(S.clip) - 1)
        rgb = S.rgb(f).copy()
        g = current_geom()
        masks = C.preview_masks.get(f, {})
        if masks:
            names = sorted(masks)
            rgb = render.overlay(rgb, {i: masks[n] for i, n in enumerate(names)},
                                 {i: (255, 80, 60) for i in range(len(names))}, {i: n for i, n in enumerate(names)},
                                 [], None)
        n_vis = 0
        if g is not None and C.landmarks and g.valid[f]:
            views = gt.landmark_views(g, [l for l in C.landmarks if l.include], radius_of, frames=[f])
            for v in views:
                if not v.any_in[0] or v.rng[0] > C.seed.max_range * 1.5:
                    continue
                n_vis += 1
                col = KIND_RGB.get(v.lm.kind, (255, 255, 255))
                sel = v.lm.name == C.selected
                S_ = gt.shape_samples(v.lm, v.radius)[1:17]  # outline ring at the landmark's height
                uv, z, _ = g.project(S_, [f])
                ring = uv[0][np.isfinite(uv[0, :, 0])]
                if len(ring) >= 3 and (z[0] > 0.05).all():
                    cv2.polylines(rgb, [np.round(ring).astype(np.int32)], True, col, 2 if sel else 1, cv2.LINE_AA)
                if np.isfinite(v.uv[0, 0]):
                    c = tuple(int(round(t)) for t in v.uv[0])
                    cv2.circle(rgb, c, 7 if sel else 5, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(rgb, c, 5 if sel else 4, (255, 212, 0) if sel else col, -1, cv2.LINE_AA)
                    s = f"{v.lm.name} {v.rng[0]:.1f}m"
                    cv2.putText(rgb, s, (c[0] + 8, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(rgb, s, (c[0] + 8, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        prev_img.set_source(render.to_data_url(rgb))
        fr = S.clip.frames[f]
        prev_info.set_text(f"frame {f}/{len(S.clip) - 1} · stamp {fr['stamp_ns'] / 1e9:.3f}s · "
                           + ("pose invalid here · " if g is not None and not g.valid[f] else "")
                           + (f"{n_vis} landmarks in view" if g is not None else "load TF to project landmarks")
                           + (f" · {len(masks)} depth masks" if masks else ""))

    async def preview_depth():
        g = current_geom()
        if g is None or not C.landmarks:
            ui.notify("load a survey and TF first", type="warning")
            return
        f = S.frame
        lms = [l for l in C.landmarks if l.include]

        def work():
            ds = ensure_depth()
            near = ds.nearest([f])
            if f not in near:
                raise LookupError("no depth frame captured with this colour frame (header stamps > 12 ms apart)")
            views = gt.landmark_views(g, lms, radius_of)
            _, stamp, d = next(ds.read([near[f]]))
            p = gt.SeedParams(**{**C.seed.__dict__, "kinds": tuple(KINDS)})
            return gt.depth_masks_for_frame(g, ds, d, f, views, p, stamp)

        m = await h.job("depth masks for this frame", work)
        if m is not None:
            C.preview_masks = {f: m}
            draw_preview()
            if not m:
                ui.notify("no landmark has depth points on this frame", type="info")

    # ---------------- seeding ----------------
    async def seed():
        g = current_geom()
        if S.clip is None or S.store is None:
            ui.notify("open a clip in the Label tab first", type="warning")
            return
        if g is None or not C.landmarks:
            ui.notify("load a survey and the clip's TF first", type="warning")
            return
        kinds = tuple(k for k in KINDS if kind_boxes[k].value)
        if not kinds:
            ui.notify("pick at least one landmark kind", type="warning")
            return
        C.seed.kinds = kinds
        store = S.store
        lms = [l for l in C.landmarks if l.include and l.kind in kinds]
        existing = {l.name: store.find_objects(gt.CLASS_FOR_KIND[l.kind], l.name) for l in lms}
        existing = {k: v for k, v in existing.items() if v}
        if C.on_existing == "skip":
            lms = [l for l in lms if l.name not in existing]
        if not lms:
            ui.notify("every selected landmark is already an object in this clip (set 'existing' to replace)",
                      type="info")
            return
        for k in kinds:  # landmark classes must be thing classes in this clip
            cls = gt.CLASS_FOR_KIND[k]
            if store.kind_of(cls) == STUFF and any(o.category == cls for o in store.objects.values()):
                ui.notify(f"'{cls}' is a stuff class in this clip; landmarks are seeded as things", type="warning")
                return
        method = C.method
        params = gt.SeedParams(**C.seed.__dict__)

        def work():
            if method == "backproj":
                ds = None
                if params.occlusion_check:
                    try:
                        ds = ensure_depth()
                    except Exception:
                        ds = None
                return gt.seed_backprojection(g, lms, radius_of, params, ds, progress=lambda p: setattr(S, "progress", p))
            ds = ensure_depth()
            return gt.seed_depth(g, lms, radius_of, params, ds, "masks" if method == "depth_masks" else "prompts",
                                 progress=lambda p: setattr(S, "progress", p), cancel=lambda: S.cancel)

        res = await h.job("seeding landmarks", work)
        if res is None:
            return
        seeds, rep = res
        if S.store is not store:
            ui.notify("the clip changed while seeding; nothing was added", type="warning")
            return
        replaced = 0
        if C.on_existing == "replace":
            for s in seeds:
                for oid in store.find_objects(s.category, s.tag):
                    store.delete_object(oid)
                    replaced += 1
        for s in seeds:
            store.add_category(s.category, THING)
        ids = store.add_seeds(seeds)
        C.report = rep.text() + (f" · replaced {replaced}" if replaced else "") + (
            f" · {len(existing)} already in the clip, left as they were" if existing and C.on_existing == "skip" else "")
        report_label.set_text(C.report)
        h.after_seed()
        await h.job("saving labels", store.save, S.tracker.model_id if S.tracker else "")
        ui.notify(f"{len(ids)} objects added ({METHODS[method]})"
                  + ("; Propagate in the Label tab to track them" if method != "depth_masks" else ""),
                  type="positive", multi_line=True)

    # ---------------- layout ----------------
    with ui.row().classes("w-full no-wrap items-start gap-3 p-2"):
        # ---- left: survey + parameters ----
        with ui.column().classes("w-72 shrink-0 gap-1"):
            with ui.card().classes("w-full p-2 gap-1"):
                ui.label("Landmark survey").classes("text-weight-bold")
                survey_select = ui.select(survey_options(), label=f"surveys under {cfg.survey_root}") \
                    .classes("w-full")
                survey_path = ui.input("…or path to a dir of landmark bags").classes("w-full")
                with ui.row().classes("gap-1"):
                    ui.button("Load survey", on_click=lambda: load()).props("dense color=primary")
                    ui.button(icon="refresh", on_click=lambda: survey_select.set_options(survey_options())) \
                        .props("dense flat").tooltip("rescan survey root")
                ui.label("one bag per landmark (/pointcloud); the name gives the kind: rock / crater / flag") \
                    .classes("text-xs text-grey-7")
            with ui.card().classes("w-full p-2 gap-1"):
                ui.label("Costmap").classes("text-weight-bold")
                p = C.params
                inputs = {}
                with ui.grid(columns=2).classes("w-full gap-1"):
                    for k in KINDS:
                        inputs[f"r:{k}"] = ui.number(f"{k} radius m", value=p.radius[k], min=0.01, step=0.05,
                                                     format="%.2f",
                                                     on_change=lambda e, k=k: set_param("radius", e.value, k)) \
                            .props("dense")
                    inputs["robot_radius"] = ui.number("robot radius m", value=p.robot_radius, min=0, step=0.05,
                                                       format="%.2f",
                                                       on_change=lambda e: set_param("robot_radius", e.value)).props("dense")
                    inputs["inflation_radius"] = ui.number("inflation m", value=p.inflation_radius, min=0, step=0.1,
                                                           format="%.2f",
                                                           on_change=lambda e: set_param("inflation_radius", e.value)) \
                        .props("dense").tooltip("cost decays to 0 this far from an obstacle edge")
                    inputs["cost_scaling"] = ui.number("cost scaling", value=p.cost_scaling, min=0.1, step=0.5,
                                                       format="%.1f",
                                                       on_change=lambda e: set_param("cost_scaling", e.value)).props("dense")
                    inputs["resolution"] = ui.number("resolution m", value=p.resolution, min=0.01, max=0.5,
                                                     step=0.01, format="%.2f",
                                                     on_change=lambda e: set_param("resolution", e.value)).props("dense")
                    inputs["workspace_pad"] = ui.number("workspace pad m", value=p.workspace_pad, step=0.1,
                                                        format="%.2f",
                                                        on_change=lambda e: set_param("workspace_pad", e.value)) \
                        .props("dense").tooltip("grow (+) or shrink (-) the flag polygon")
                    inputs["outside"] = ui.select(list(cmod.OUTSIDE_MODES), value=p.outside, label="outside flags",
                                                  on_change=lambda e: set_param("outside", e.value)).props("dense")
                inputs["workspace_from_flags"] = ui.switch("workspace = polygon through flags",
                                                           value=p.workspace_from_flags,
                                                           on_change=lambda e: set_param("workspace_from_flags", e.value))
                inputs["flags_are_obstacles"] = ui.switch("flags are obstacles", value=p.flags_are_obstacles,
                                                          on_change=lambda e: set_param("flags_are_obstacles", e.value))
                ui_["params"] = inputs
                ui.button("Save costmap", on_click=save).props("dense")
                saved_label = ui.label("").classes("text-xs text-grey-7 break-all")
                ui.label("nav2 costs: 254 lethal (inside a hazard), 253 inscribed (within robot radius), "
                         "then 252·exp(-scaling·(d - robot radius)) out to the inflation radius. Saved as "
                         "map_server png + yaml, the raw grid (.npy) and the landmarks + edits (.json) under "
                         "<labels-root>/costmaps/.").classes("text-xs text-grey-7")

        # ---- centre: map + landmark list ----
        with ui.column().classes("grow gap-1 min-w-0"):
            map_img = ui.interactive_image(on_mouse=on_map_mouse, events=["mousedown"]) \
                .style("image-rendering:pixelated;cursor:crosshair;width:100%")
            map_hint = ui.label("").classes("text-xs text-grey-7")
            cursor_label = ui.label("").classes("mono")
            with ui.row().classes("gap-3 text-xs items-center"):
                for k, c in KIND_RGB.items():
                    with ui.row().classes("items-center gap-1"):
                        ui.element("div").style(f"width:10px;height:10px;border-radius:5px;background:rgb{c}")
                        ui.label(k)
                ui.label("· dashed green = workspace · blue = camera track · yellow = camera now + FOV") \
                    .classes("text-grey-7")
            with ui.card().classes("w-full p-2 gap-0"):
                ui.label("Landmarks").classes("text-weight-bold")
                with ui.scroll_area().classes("w-full h-[38vh]"):
                    landmark_list()

        # ---- right: TF, preview, seeding ----
        with ui.column().classes("w-[560px] shrink-0 gap-1"):
            with ui.card().classes("w-full p-2 gap-1"):
                ui.label("Clip ↔ world (TF)").classes("text-weight-bold")
                rover_select = ui.select({"": "(auto: best overlap)"}, value="",
                                         label="rover bag with /tf + mocap pose").classes("w-full")
                urdf_input = ui.input("URDF (blank = /robot_description in the bag)",
                                      value=str(C.tf_cfg.urdf or "")).classes("w-full")
                with ui.row().classes("w-full no-wrap gap-1"):
                    body_select = ui.select({"": "(auto)"}, value="", label="mocap body (child of world)") \
                        .classes("w-1/2")
                    marker_select = ui.select({"": "(auto)"}, value="", label="≡ URDF marker link",
                                              with_input=True).classes("w-1/2") \
                        .tooltip("the URDF link the mocap rigid body's origin is (e.g. mocap_origin_link)")
                flip_select = ui.select({"auto": "auto (rig calib, else yes for 180° clips)", "yes": "yes", "no": "no"},
                                        value={None: "auto", True: "yes", False: "no"}[C.tf_cfg.camera_flipped],
                                        label="camera rolled 180° vs its TF frame?").classes("w-full") \
                    .tooltip("yes if the URDF / TF doesn't model the upside-down camera mount (landmarks then "
                             "appear point-mirrored in the preview)")
                corr_input = ui.input("base correction: roll pitch yaw (deg), blank = rig calib / none",
                                      value=" ".join(f"{v:g}" for v in (C.tf_cfg.base_correction_rpy_deg or []))) \
                    .classes("w-full").tooltip(
                        "constant rotation Δ of the true base_link vs. the designed one (mocap pose through the URDF); "
                        "everything below base_link (cameras) moves with it. python -m labeler.imu_calib <rover bag> "
                        "estimates the base part from the IMU + driving direction")
                ui.button("Load TF for this clip", on_click=load_tf).props("dense color=primary")
                tf_status = ui.label("").classes("mono whitespace-pre-wrap text-xs")
            with ui.card().classes("w-full p-2 gap-1"):
                with ui.row().classes("w-full items-center gap-2"):
                    ui.label("Projection preview").classes("text-weight-bold")
                    ui.space()
                    ui.button("Depth masks here", on_click=preview_depth).props("dense flat size=sm") \
                        .tooltip("segment every landmark on this frame from depth (preview only)")
                    ui.button(icon="layers_clear", on_click=lambda: (C.preview_masks.clear(), draw_preview())) \
                        .props("dense flat size=sm").tooltip("hide depth masks")
                prev_img = ui.interactive_image().classes("w-full")
                with ui.row().classes("items-center w-full no-wrap gap-1"):
                    ui.button(icon="chevron_left", on_click=lambda: set_frame(S.frame - 1)).props("dense flat")
                    frame_slider = ui.slider(min=0, max=1, value=0,
                                             on_change=lambda e: (h.goto(int(e.value)), refresh_frame())) \
                        .classes("grow").props("label")
                    ui.button(icon="chevron_right", on_click=lambda: set_frame(S.frame + 1)).props("dense flat")
                prev_info = ui.label("").classes("mono text-xs")
            with ui.card().classes("w-full p-2 gap-1"):
                ui.label("Seed the clip's labels").classes("text-weight-bold")
                ui.radio(METHODS, value=C.method, on_change=lambda e: setattr(C, "method", e.value)).props("dense")
                with ui.row().classes("items-center gap-2"):
                    ui.label("kinds").classes("text-xs text-grey-7")
                    kind_boxes = {k: ui.checkbox(k, value=k in C.seed.kinds).props("dense") for k in KINDS}
                with ui.grid(columns=3).classes("w-full gap-1"):
                    ui.number("max range m", value=C.seed.max_range, min=0.5, step=0.5, format="%.1f",
                              on_change=lambda e: setattr(C.seed, "max_range", float(e.value or 6))).props("dense") \
                        .tooltip("landmarks farther than this from the camera are out of view")
                    ui.number("keyframes / object", value=C.seed.keyframes, min=1, max=10, step=1, format="%d",
                              on_change=lambda e: setattr(C.seed, "keyframes", int(e.value or 1))).props("dense") \
                        .tooltip("prompted frames per object, spread over the frames it's in view")
                    ui.select({"point": "point", "box": "box", "point+box": "point + box"}, value=C.seed.prompt,
                              label="backproj. prompt",
                              on_change=lambda e: setattr(C.seed, "prompt", e.value)).props("dense") \
                        .tooltip("box = the landmark's radius sphere / crater disc projected")
                    ui.number("min height m", value=C.seed.min_height, min=0, step=0.01, format="%.2f",
                              on_change=lambda e: setattr(C.seed, "min_height", float(e.value or 0))).props("dense") \
                        .tooltip("depth: rock / flag points must stand this far above the local ground")
                    ui.number("depth stride", value=C.seed.depth_stride, min=1, max=8, step=1, format="%d",
                              on_change=lambda e: setattr(C.seed, "depth_stride", int(e.value or 2))).props("dense")
                    ui.select({"skip": "skip", "replace": "replace"}, value=C.on_existing, label="existing objects",
                              on_change=lambda e: setattr(C, "on_existing", e.value)).props("dense") \
                        .tooltip("landmarks that already have an object (same class + tag = landmark name)")
                ui.switch("occlusion check with depth (backprojection)", value=C.seed.occlusion_check,
                          on_change=lambda e: setattr(C.seed, "occlusion_check", bool(e.value)))
                ui.button("Seed clip", on_click=seed).props("dense color=primary")
                report_label = ui.label(C.report).classes("text-xs text-grey-8")
                ui.label("Objects are tagged with the landmark name. Prompts / masks show up in the Label tab; "
                         "Propagate there (over a frame window you choose) to track prompted ones.") \
                    .classes("text-xs text-grey-7")

    def on_show():
        """Called when the tab is opened: follow clip / frame changes made in the Label tab."""
        if S.clip is not None:
            frame_slider._props["max"] = max(len(S.clip) - 1, 1)
            frame_slider.update()
            if frame_slider.value != S.frame:
                frame_slider.set_value(S.frame)
        tf_status.set_text(tf_status_text())
        draw_map_overlay()
        draw_preview()

    async def on_show_async():
        on_show()
        if S.clip is not None and not S.clip.is_video and current_geom() is None and (C.tf_loaded_once or C.auto_tf):
            # the previous clip's rover bag doesn't apply (re-detect it), unless one was picked for the session
            rp = str(C.rover_pinned) if C.rover_pinned else ""
            if rp and rp not in rover_select.options:
                rover_select.set_options(rover_select.options | {rp: Path(rp).name})
            rover_select.set_value(rp)
            await load_tf()  # same URDF / alias settings, new clip

    async def preset(survey: Path | None = None, rover_bag: Path | None = None, urdf: Path | None = None):
        """Set the tab up from the landing page (MastCam + rover bag + survey sessions): TF loads when the tab opens."""
        C.rover_pinned = Path(rover_bag) if rover_bag else None
        C.tf_cfg.rover_bag = C.rover_pinned
        C.tf_cfg.urdf = Path(urdf) if urdf else None
        urdf_input.set_value(str(urdf or ""))
        rp = str(C.rover_pinned) if C.rover_pinned else ""
        rover_select.set_options({"": "(auto: best overlap)"} | ({rp: Path(rp).name} if rp else {}), value=rp)
        C.auto_tf = True
        C.geom, C.geom_clip = None, None
        if survey and (C.survey is None or Path(survey).resolve() != C.survey):
            survey_path.set_value(str(survey))
            while S.busy:  # e.g. the bag's topic is still being indexed
                await asyncio.sleep(0.1)
            await load(survey)

    def unpin():
        """A session without a rover bag of its own: auto-detect again, don't load TF by itself."""
        if C.rover_pinned is not None:
            C.rover_pinned, C.tf_cfg.rover_bag = None, None
            rover_select.set_value("")
        C.auto_tf = False

    rebuild()
    if C.survey is None and cfg.survey:
        ui.timer(0.1, lambda: load(cfg.survey), once=True)
    return TabApi(on_show=on_show_async, preset=preset, unpin=unpin)


@dataclass
class TabApi:
    on_show: Callable       # async: the tab was opened
    preset: Callable        # async preset(survey=, rover_bag=, urdf=)
    unpin: Callable         # forget the session's rover bag
